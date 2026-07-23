from __future__ import annotations

"""HMI da estacao (customtkinter, modo claro).

Modelo event-driven (arquitetura secao 14): o operador aciona a captura de uma
peca, o sistema inspeciona e mostra OK/NOK + motivo. A inspecao roda numa thread
secundaria e publica o resultado numa fila; a UI le a fila na thread principal
via after() — nenhum widget e tocado fora da main thread.
"""

import argparse
import queue
import threading
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image

from ..acquisition.camera_source import CameraFrameSource
from ..config import load_config
from ..io.imageio import imread, imwrite
from ..station import InspectionOutcome, Station
from .state import HMIState

POLL_MS = 40
DISPLAY_W = 740   # largura de exibicao com 1 painel
PANEL_W = 460     # largura por painel quando ha varias cameras lado a lado

# Modos de inspecao: rotulo na HMI -> station YAML que o implementa. Trocar de
# modo remonta a estacao inteira (os configs diferem em cameras e modulos), nao
# so o modulo — por isso e um config por modo, e nao uma flag dentro de um.
# So aparecem no seletor os modos cujo arquivo existe.
MODES: dict[str, str] = {
    "ROI · presenca (sem modelo)": "config/station.rod_presence.yaml",
    "YOLO · contagem · 2 cameras": "config/station.yaml",
    "YOLO · contagem · 1 camera": "config/station.yolo_1cam.yaml",
}
DEFAULT_MODE_CONFIG = "config/station.rod_presence.yaml"

# Rotulo da fonte 'file' no dropdown de cameras (as webcams viram "Webcam N").
FILE_SOURCE_LABEL = "Arquivo (pasta)"


def _mode_label(config_path: str) -> str:
    """Rotulo do modo para um caminho de config (ou o proprio caminho, se avulso)."""
    target = Path(config_path)
    for label, path in MODES.items():
        if Path(path) == target:
            return label
    return target.name


def available_modes() -> dict[str, str]:
    """Modos cujo YAML existe no disco."""
    return {label: path for label, path in MODES.items() if Path(path).exists()}

# Paleta (modo claro, visual limpo).
BG_APP = "#eef1f6"        # fundo da janela
CARD = "#ffffff"          # cards
INK = "#111827"           # texto principal
SUBTLE = "#6b7280"        # texto secundario
LINE = "#e5e7eb"          # divisorias / molduras
PRIMARY = "#2563eb"       # acento
PRIMARY_HOVER = "#1d4ed8"
SECONDARY = "#f3f4f6"     # botao secundario
SECONDARY_HOVER = "#e5e7eb"
OK_C = "#16a34a"
NOK_C = "#dc2626"

# Estados do banner de veredito: (cor de fundo, cor do texto).
VERDICT = {
    "ready": ("#e5e7eb", "#374151"),
    "busy": ("#dbeafe", "#1d4ed8"),
    "ok": (OK_C, "#ffffff"),
    "nok": (NOK_C, "#ffffff"),
    "error": ("#7f1d1d", "#ffffff"),
    "none": ("#9ca3af", "#ffffff"),
}


class InspectorHMI(ctk.CTk):
    def __init__(self, config_path: str):
        super().__init__()
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")

        self.title("Estacao de Inspecao de Hastes")
        self.geometry("1240x800")
        self.minsize(1040, 700)
        self.configure(fg_color=BG_APP)

        self.config_path = config_path
        self.station = Station(load_config(config_path))
        self.station.open()
        self.active_cam = self.station.camera_ids[0]

        self._state = HMIState()
        self._restore_reference_dir()
        self._restore_camera_sources()

        self._queue: queue.Queue = queue.Queue(maxsize=4)
        self._preview_stop = threading.Event()
        self._preview_thread: threading.Thread | None = None
        self._busy = False
        self._ctk_imgs: dict[str, ctk.CTkImage] = {}   # ref por camera (evita GC)
        self._last_preview: dict[str, np.ndarray] = {}  # ultimo frame cru do preview
        self._found_cams: list[int] = []               # webcams achadas no scan
        self._n_total = self._n_ok = self._n_nok = 0

        self._build_fonts()
        self._build_ui()
        self._refresh_roi_status()
        self._update_stats()
        self._scan_cameras()
        self.after(POLL_MS, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _restore_reference_dir(self) -> None:
        """Reabre na ultima peca (categoria) usada, se ainda existir — evita ter
        de reselecionar a cada sessao. So se a camera ativa usa rod_presence."""
        if not self.station.reference_dir(self.active_cam):
            return
        saved = self._state.get_reference_dir(self.active_cam)
        if saved and Path(saved).exists():
            try:
                self.station.set_reference_dir(saved)
            except Exception:  # noqa: BLE001 — estado velho nao deve travar a abertura
                pass

    # ---------- Estilo ----------

    def _build_fonts(self) -> None:
        self.f_title = ctk.CTkFont(size=20, weight="bold")
        self.f_section = ctk.CTkFont(size=11, weight="bold")
        self.f_body = ctk.CTkFont(size=13)
        self.f_btn = ctk.CTkFont(size=13, weight="bold")
        self.f_verdict = ctk.CTkFont(size=30, weight="bold")
        self.f_mono = ctk.CTkFont(family="Consolas", size=13)

    def _section(self, parent, text: str) -> None:
        ctk.CTkLabel(parent, text=text.upper(), font=self.f_section, text_color=SUBTLE).pack(
            anchor="w", padx=20, pady=(16, 6)
        )

    def _secondary_btn(self, parent, text, command):
        return ctk.CTkButton(
            parent, text=text, command=command, height=40, anchor="w",
            font=self.f_body, corner_radius=8,
            fg_color=SECONDARY, hover_color=SECONDARY_HOVER, text_color=INK,
        )

    # ---------- UI ----------

    def _build_ui(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header
        header = ctk.CTkFrame(self, fg_color=CARD, corner_radius=0, height=66)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_propagate(False)
        ctk.CTkLabel(header, text="Estacao de Inspecao de Hastes", font=self.f_title, text_color=INK).pack(
            side="left", padx=24
        )
        ctk.CTkLabel(
            header, text=f"●  {self.station.cfg.station_id}", font=self.f_body, text_color=OK_C
        ).pack(side="right", padx=24)

        # Sidebar
        side = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, width=300)
        side.grid(row=1, column=0, sticky="ns", padx=(16, 8), pady=16)
        side.grid_propagate(False)

        # Modo de inspecao — troca a estacao inteira (ROI <-> YOLO) em runtime.
        # Escondido se so ha um modo disponivel (nada a escolher).
        modes = available_modes()
        if len(modes) > 1:
            self._section(side, "Modo")
            self.mode_var = ctk.StringVar(value=_mode_label(self.config_path))
            ctk.CTkOptionMenu(
                side, variable=self.mode_var, values=list(modes),
                command=self._on_mode_selected, height=40, font=self.f_body,
                corner_radius=8, fg_color=SECONDARY, button_color=LINE,
                button_hover_color=SECONDARY_HOVER, text_color=INK,
                dropdown_fg_color=CARD, dropdown_text_color=INK,
                dropdown_hover_color=SECONDARY,
            ).pack(fill="x", padx=20, pady=(0, 2))

        self._section(side, "Cameras")
        self.source_vars: dict[str, ctk.StringVar] = {}
        self.source_menus: dict[str, ctk.CTkOptionMenu] = {}
        for c in self.station.cfg.cameras:
            role = f" · {c.role}" if c.role else ""
            ctk.CTkLabel(
                side, text=f"{c.id}{role}", font=self.f_body, text_color=INK
            ).pack(anchor="w", padx=20)
            var = ctk.StringVar(value=self._source_label(c.source))
            menu = ctk.CTkOptionMenu(
                side, variable=var, values=self._source_values(c),
                command=lambda label, cam_id=c.id: self._on_source_selected(cam_id, label),
                height=30, font=self.f_body, corner_radius=8, fg_color=SECONDARY,
                button_color=LINE, button_hover_color=SECONDARY_HOVER, text_color=INK,
                dropdown_fg_color=CARD, dropdown_text_color=INK,
                dropdown_hover_color=SECONDARY,
            )
            menu.pack(fill="x", padx=20, pady=(0, 6))
            self.source_vars[c.id] = var
            self.source_menus[c.id] = menu
        self.scan_btn = ctk.CTkButton(
            side, text="🔄  Atualizar cameras", command=self._scan_cameras, height=30,
            font=self.f_body, corner_radius=8, fg_color=SECONDARY,
            hover_color=SECONDARY_HOVER, text_color=INK,
        )
        self.scan_btn.pack(fill="x", padx=20, pady=(0, 2))
        self.roi_status = ctk.CTkLabel(side, text="—", font=self.f_body, text_color=SUBTLE)
        self.roi_status.pack(anchor="w", padx=20, pady=(6, 0))

        # Peca / categoria — troca a peca inspecionada em tempo de execucao.
        # So aparece quando a camera ativa usa rod_presence (tem golden+rois).
        if self.station.reference_dir(self.active_cam):
            self._section(side, "Peca")
            self.category_var = ctk.StringVar(value=self.station.current_category() or "—")
            self.category_menu = ctk.CTkOptionMenu(
                side, variable=self.category_var, values=self._category_values(),
                command=self._on_category_selected, height=40, font=self.f_body,
                corner_radius=8, fg_color=SECONDARY, button_color=LINE,
                button_hover_color=SECONDARY_HOVER, text_color=INK,
                dropdown_fg_color=CARD, dropdown_text_color=INK,
                dropdown_hover_color=SECONDARY,
            )
            self.category_menu.pack(fill="x", padx=20, pady=(0, 6))
            cat_row = ctk.CTkFrame(side, fg_color="transparent")
            cat_row.pack(fill="x", padx=20, pady=(0, 2))
            ctk.CTkButton(
                cat_row, text="➕  Nova", command=self._new_category, height=36,
                font=self.f_body, corner_radius=8, fg_color=SECONDARY,
                hover_color=SECONDARY_HOVER, text_color=INK,
            ).pack(side="left", expand=True, fill="x", padx=(0, 4))
            ctk.CTkButton(
                cat_row, text="📁  Pasta...", command=self._browse_category, height=36,
                font=self.f_body, corner_radius=8, fg_color=SECONDARY,
                hover_color=SECONDARY_HOVER, text_color=INK,
            ).pack(side="left", expand=True, fill="x", padx=(4, 0))

        self._section(side, "Acoes")
        self.capture_btn = ctk.CTkButton(
            side, text="▶   Capturar e inspecionar", command=self._trigger_capture,
            height=52, font=self.f_btn, corner_radius=10,
            fg_color=PRIMARY, hover_color=PRIMARY_HOVER,
        )
        self.capture_btn.pack(fill="x", padx=20, pady=(0, 10))

        self.preview_btn = self._secondary_btn(side, "📷   Preview camera", self._toggle_preview)
        self.preview_btn.pack(fill="x", padx=20, pady=4)
        self._secondary_btn(side, "📸   Salvar frame do preview", self._save_preview_frame).pack(
            fill="x", padx=20, pady=4
        )
        self._secondary_btn(side, "🖼   Testar com imagem...", self._test_with_image).pack(
            fill="x", padx=20, pady=4
        )
        self._secondary_btn(side, "🎯   Configurar ROIs", self._open_roi_editor).pack(
            fill="x", padx=20, pady=4
        )

        # Estatisticas (rodape da sidebar)
        self._section(side, "Sessao")
        stats_card = ctk.CTkFrame(side, fg_color=BG_APP, corner_radius=10)
        stats_card.pack(fill="x", padx=20, pady=(0, 18))
        self.stats = ctk.CTkLabel(stats_card, text="", font=self.f_mono, text_color=INK, justify="left")
        self.stats.pack(anchor="w", padx=14, pady=10)

        # Main
        main = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16)
        main.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=16)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)

        self.verdict = ctk.CTkLabel(
            main, text="PRONTO", font=self.f_verdict, corner_radius=12, height=64,
            fg_color=VERDICT["ready"][0], text_color=VERDICT["ready"][1],
        )
        self.verdict.grid(row=0, column=0, sticky="ew", padx=18, pady=(18, 10))

        # Um painel por camera (angulos lado a lado). Ambos ficam sempre visiveis.
        canvas = ctk.CTkFrame(main, fg_color="transparent")
        canvas.grid(row=1, column=0, sticky="nsew", padx=18, pady=4)
        canvas.grid_rowconfigure(0, weight=1)
        self.image_labels: dict[str, ctk.CTkLabel] = {}
        for col, cam_id in enumerate(self.station.camera_ids):
            canvas.grid_columnconfigure(col, weight=1)
            panel = ctk.CTkFrame(canvas, fg_color=BG_APP, corner_radius=12)
            panel.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0))
            cam = next(c for c in self.station.cfg.cameras if c.id == cam_id)
            title = cam_id + (f"  ·  {cam.role}" if cam.role else "")
            ctk.CTkLabel(panel, text=title, font=self.f_section, text_color=SUBTLE).pack(
                anchor="w", padx=12, pady=(10, 0)
            )
            lbl = ctk.CTkLabel(
                panel, text="Aperte  ▶ Capturar e inspecionar",
                font=self.f_body, text_color=SUBTLE,
            )
            lbl.pack(expand=True, fill="both", padx=12, pady=12)
            self.image_labels[cam_id] = lbl

        self.reason = ctk.CTkLabel(
            main, text="", font=self.f_body, text_color=NOK_C, wraplength=820, justify="left"
        )
        self.reason.grid(row=2, column=0, sticky="ew", padx=18, pady=(8, 18))

    # ---------- Helpers de estado ----------

    def _set_verdict(self, state: str, text: str) -> None:
        bg, fg = VERDICT.get(state, VERDICT["ready"])
        self.verdict.configure(text=text, fg_color=bg, text_color=fg)

    def _yolo_modules(self) -> list:
        """Todas as instancias de YoloCountModule montadas na estacao."""
        return [
            m
            for mods in self.station.modules_by_camera.values()
            for m in mods
            if getattr(m, "name", "") == "yolo_count"
        ]

    def _refresh_roi_status(self) -> None:
        """Atualiza a linha de status da sidebar. Mostra estado das ROIs quando a
        camera usa rod_presence; senao, o estado do modelo YOLO."""
        ref = self.station.reference_dir(self.active_cam)
        if ref:
            from ..detection.roi_presence import has_config, load_rois

            if has_config(ref):
                try:
                    _, rois = load_rois(ref)
                    self.roi_status.configure(text=f"● ROIs: {len(rois)} configuradas", text_color=OK_C)
                except Exception:
                    self.roi_status.configure(text="● rois.json invalido", text_color=NOK_C)
            else:
                self.roi_status.configure(text="● ROIs nao configuradas", text_color="#d97706")
            return

        # Sem reference_dir: estacao YOLO (ou sem modulo de referencia).
        yolo = self._yolo_modules()
        if not yolo:
            self.roi_status.configure(text="● pronto", text_color=SUBTLE)
        elif all(m.detector.is_ready() for m in yolo):
            self.roi_status.configure(text="● modelo YOLO carregado", text_color=OK_C)
        else:
            self.roi_status.configure(
                text="● modelo indisponivel — ver docs/treino_yolo.md", text_color="#d97706"
            )

    # ---------- Fonte da camera (arquivo <-> webcam N) ----------

    def _source_label(self, src) -> str:
        """Rotulo do dropdown para um SourceConfig."""
        return f"Webcam {src.index}" if src.type == "camera" else FILE_SOURCE_LABEL

    def _source_values(self, cam) -> list[str]:
        """Opcoes de fonte para uma camera: pasta do YAML + webcams do scan.
        O valor atual sempre entra (mesmo antes do scan achar a webcam)."""
        vals = [FILE_SOURCE_LABEL] if cam.source.path else []
        vals += [f"Webcam {i}" for i in self._found_cams]
        cur = self._source_label(cam.source)
        if cur not in vals:
            vals.append(cur)
        return vals

    def _scan_cameras(self) -> None:
        """Procura webcams conectadas em segundo plano (nao trava a UI) e
        atualiza os dropdowns via fila quando terminar."""
        self.scan_btn.configure(state="disabled", text="🔄  Procurando...")

        def worker():
            found = CameraFrameSource.list_available()
            try:
                self._queue.put_nowait(("cameras", found))
            except queue.Full:
                # abre espaco descartando um frame de preview — o resultado
                # do scan e raro e nao pode se perder (o botao ficaria preso)
                try:
                    self._queue.get_nowait()
                    self._queue.put_nowait(("cameras", found))
                except (queue.Empty, queue.Full):
                    pass

        threading.Thread(target=worker, daemon=True).start()

    def _apply_camera_scan(self, found: list[int]) -> None:
        self._found_cams = found
        self.scan_btn.configure(state="normal", text="🔄  Atualizar cameras")
        for c in self.station.cfg.cameras:
            menu = self.source_menus.get(c.id)
            if menu is not None and menu.winfo_exists():
                menu.configure(values=self._source_values(c))

    def _on_source_selected(self, cam_id: str, label: str) -> None:
        cam = next(c for c in self.station.cfg.cameras if c.id == cam_id)
        if label == self._source_label(cam.source):
            return  # re-selecao do valor atual
        if self._busy:
            messagebox.showinfo("Ocupado", "Aguarde a inspecao em andamento terminar.")
            self.source_vars[cam_id].set(self._source_label(cam.source))
            return

        self._stop_preview()
        if self._preview_thread and self._preview_thread.is_alive():
            self._preview_thread.join(timeout=1)
        self._last_preview.pop(cam_id, None)

        if label == FILE_SOURCE_LABEL:
            src_type, index = "file", 0
        else:
            src_type, index = "camera", int(label.split()[-1])
        try:
            self.station.set_camera_source(cam_id, src_type, index)
        except Exception as exc:  # noqa: BLE001 — rollback ja aconteceu na Station
            messagebox.showerror("Erro", f"Falha ao trocar a fonte de {cam_id}:\n{exc}")
            self.source_vars[cam_id].set(self._source_label(cam.source))
            return
        self._state.set_camera_source(cam_id, src_type, index)

    def _restore_camera_sources(self) -> None:
        """Reaplica a fonte escolhida na ultima sessao (ex.: webcam 1) por
        camera. Best-effort: webcam desconectada nao trava a abertura."""
        for c in self.station.cfg.cameras:
            saved = self._state.get_camera_source(c.id)
            if not saved:
                continue
            s_type = saved.get("type")
            s_index = int(saved.get("index", 0))
            same = s_type == c.source.type and (s_type != "camera" or s_index == c.source.index)
            if same:
                continue
            try:
                self.station.set_camera_source(c.id, s_type, s_index)
            except Exception:  # noqa: BLE001
                pass

    # ---------- Modo (ROI <-> YOLO) ----------

    def _on_mode_selected(self, label: str) -> None:
        path = MODES.get(label)
        if not path or Path(path) == Path(self.config_path):
            return
        self._switch_mode(path, label)

    def _switch_mode(self, path: str, label: str) -> None:
        """Remonta a estacao a partir de outro station YAML e reconstroi a UI.

        A estacao atual e fechada ANTES de abrir a nova: os dois modos podem
        usar a mesma webcam, que nao abre duas vezes. Se o YAML novo estiver
        quebrado, reabre o modo anterior (rollback) em vez de ficar sem estacao.
        """
        if self._busy:
            messagebox.showinfo("Ocupado", "Aguarde a inspecao em andamento terminar.")
            self.mode_var.set(_mode_label(self.config_path))
            return

        self._stop_preview()
        if self._preview_thread and self._preview_thread.is_alive():
            self._preview_thread.join(timeout=1)
        self._drain_queue()
        self._last_preview.clear()
        self.station.close()

        try:
            new_station = Station(load_config(path))
            new_station.open()
        except Exception as exc:  # noqa: BLE001 — config quebrado nao derruba a HMI
            try:
                self.station.open()  # rollback: volta ao modo anterior
            except Exception:  # noqa: BLE001 — sem estacao so resta avisar
                pass
            messagebox.showerror("Erro", f"Falha ao carregar o modo '{label}':\n{exc}")
            self.mode_var.set(_mode_label(self.config_path))
            return

        self.station = new_station
        self.config_path = path
        self._state.set_config_path(path)
        self.active_cam = self.station.camera_ids[0]
        self._restore_reference_dir()
        self._restore_camera_sources()

        self._rebuild_ui()
        self._set_verdict("ready", "PRONTO")
        self.reason.configure(text="")

    def _drain_queue(self) -> None:
        """Descarta itens da estacao anterior (frames de cameras que vao sumir)."""
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass

    def _rebuild_ui(self) -> None:
        """Reconstroi a janela para o config atual.

        Necessario porque a UI depende do config: os modos tem numero de cameras
        diferente (1 painel vs 2) e a secao 'Peca' so existe no modo ROI.
        As fontes sobrevivem (nao sao widgets); _poll segue agendado na janela.
        """
        for w in self.winfo_children():
            w.destroy()
        self._ctk_imgs.clear()
        self._build_ui()
        self._refresh_roi_status()
        self._update_stats()

    # ---------- Peca / categoria ----------

    def _category_values(self) -> list[str]:
        cats = self.station.list_categories()
        return cats or ["—"]

    def _reload_categories(self) -> None:
        """Repopula o dropdown e reflete a categoria ativa."""
        self.category_menu.configure(values=self._category_values())
        self.category_var.set(self.station.current_category() or "—")

    def _on_category_selected(self, name: str) -> None:
        # Ignora placeholder e re-selecao da mesma peca (evita reload redundante).
        if name in ("—", self.station.current_category()):
            return
        try:
            self.station.select_category(name)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Erro", f"Falha ao trocar de peca: {exc}")
            self._reload_categories()
            return
        self._after_category_change()

    def _new_category(self) -> None:
        dlg = ctk.CTkInputDialog(text="Nome da nova peca/categoria:", title="Nova categoria")
        name = dlg.get_input()
        if not name or not name.strip():
            return
        try:
            self.station.create_category(name.strip())
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Erro", f"Falha ao criar categoria: {exc}")
            return
        self._reload_categories()
        self._after_category_change()
        messagebox.showinfo(
            "Nova categoria",
            "Categoria criada. Use '🎯 Configurar ROIs' para marcar as hastes "
            "sobre a imagem golden desta peca.",
        )

    def _browse_category(self) -> None:
        base = self.station.reference_base_dir()
        path = filedialog.askdirectory(
            title="Selecione a pasta da peca (golden + rois.json)",
            initialdir=str(base) if base else ".",
        )
        if not path:
            return
        try:
            self.station.set_reference_dir(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Erro", f"Falha ao trocar de peca: {exc}")
            return
        self._reload_categories()
        self._after_category_change()

    def _after_category_change(self) -> None:
        """Efeitos colaterais comuns a toda troca de peca: para preview, persiste
        a escolha, atualiza status e reseta o veredito."""
        self._stop_preview()
        ref = self.station.reference_dir(self.active_cam)
        if ref:
            self._state.set_reference_dir(self.active_cam, ref)
        self.category_var.set(self.station.current_category() or "—")
        self._refresh_roi_status()
        self._set_verdict("ready", "PRONTO")
        self.reason.configure(text="")

    def _reference_ready(self) -> bool:
        """True se a peca ativa esta pronta para inspecionar (ou nao usa rod_presence)."""
        ref = self.station.reference_dir(self.active_cam)
        if not ref:
            return True
        from ..detection.roi_presence import has_config

        return has_config(ref)

    def _update_stats(self) -> None:
        self.stats.configure(
            text=(
                f"Inspecionadas : {self._n_total:>4}\n"
                f"OK            : {self._n_ok:>4}\n"
                f"NOK           : {self._n_nok:>4}"
            )
        )

    # ---------- Trigger / inspecao ----------

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.capture_btn.configure(state="disabled" if busy else "normal")

    def _trigger_capture(self) -> None:
        if self._busy:
            return
        if not self._reference_ready():
            messagebox.showwarning(
                "Sem ROIs",
                "Esta peca ainda nao tem ROIs configuradas.\n"
                "Use '🎯 Configurar ROIs' primeiro.",
            )
            return
        self._stop_preview()
        self._set_busy(True)
        self._set_verdict("busy", "CAPTURANDO...")
        threading.Thread(target=self._capture_worker, daemon=True).start()

    def _capture_worker(self) -> None:
        try:
            outcome = self.station.capture_and_inspect()
            self._queue.put_nowait(("outcome", outcome))
        except Exception as exc:  # nunca derruba a UI
            self._queue.put_nowait(("error", str(exc)))

    def _test_with_image(self) -> None:
        if self._busy:
            return
        path = filedialog.askopenfilename(
            title="Selecione uma imagem para testar",
            filetypes=[("Imagens", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")],
        )
        if not path:
            return
        img = imread(path)
        if img is None:
            messagebox.showerror("Erro", "Falha ao decodificar a imagem.")
            return
        self._stop_preview()
        self._set_busy(True)
        self._set_verdict("busy", "INSPECIONANDO...")

        def worker():
            try:
                outcome = self.station.inspect_image(img, self.active_cam)
                self._queue.put_nowait(("outcome", outcome))
            except Exception as exc:
                self._queue.put_nowait(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    # ---------- Preview ----------

    def _toggle_preview(self) -> None:
        if self._preview_thread and self._preview_thread.is_alive():
            self._stop_preview()
            return
        if self._busy:
            return
        self._preview_stop.clear()
        self.preview_btn.configure(text="⏹   Parar preview")
        self._preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self._preview_thread.start()

    def _preview_loop(self) -> None:
        while not self._preview_stop.is_set():
            got = False
            for cam_id, src in self.station.sources.items():
                frame = src.capture()
                if frame is None:
                    continue
                got = True
                try:
                    self._queue.put_nowait(("preview", (cam_id, frame.image)))
                except queue.Full:
                    pass
            if not got:
                break
            # Fontes 'file' respondem na hora; sem esta pausa o loop vira
            # busy-wait de CPU. wait() tambem acorda imediatamente no stop.
            self._preview_stop.wait(0.03)

    def _stop_preview(self) -> None:
        self._preview_stop.set()
        self.preview_btn.configure(text="📷   Preview camera")

    def _save_preview_frame(self) -> None:
        """Salva o ultimo frame visto no preview da camera ativa.

        Com rod_presence, grava na pasta da peca ativa — vira candidata a golden
        do editor de ROIs. Nos modos sem referencia (YOLO), pergunta onde salvar
        (util para coletar imagens de treino). O frame fica retido mesmo depois
        de parar o preview: pause no enquadramento certo e salve.
        """
        img = self._last_preview.get(self.active_cam)
        if img is None:
            messagebox.showinfo(
                "Sem preview",
                "Ligue o '📷 Preview camera' e enquadre a peca antes de salvar.",
            )
            return

        ref = self.station.reference_dir(self.active_cam)
        if ref:
            Path(ref).mkdir(parents=True, exist_ok=True)
            dest = Path(ref) / datetime.now().strftime("golden_%Y%m%d_%H%M%S.png")
        else:
            path = filedialog.asksaveasfilename(
                title="Salvar frame do preview",
                defaultextension=".png",
                filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg")],
                initialfile=datetime.now().strftime("frame_%Y%m%d_%H%M%S.png"),
            )
            if not path:
                return
            dest = Path(path)

        if not imwrite(dest, img):
            messagebox.showerror("Erro", f"Falha ao salvar a imagem em:\n{dest}")
            return

        if not ref:
            messagebox.showinfo("Salvo", f"Frame salvo em:\n{dest}")
            return

        from ..detection.roi_presence import has_config

        hint = (
            "\n\nA peca ja tem uma golden configurada — no editor, use "
            "'Selecionar imagem...' para trocar pela nova."
            if has_config(ref)
            else ""
        )
        if messagebox.askyesno(
            "Golden salva",
            f"Frame salvo em:\n{dest}\n\nAbrir o editor de ROIs para marcar as hastes agora?{hint}",
        ):
            self._open_roi_editor()

    # ---------- ROI editor ----------

    def _open_roi_editor(self) -> None:
        ref = self.station.reference_dir(self.active_cam)
        if not ref:
            messagebox.showinfo("Info", "A camera ativa nao usa rod_presence.")
            return
        Path(ref).mkdir(parents=True, exist_ok=True)
        self._stop_preview()
        from .roi_editor import ROIEditor

        editor = ROIEditor(self, ref)
        self.wait_window(editor)
        try:
            self.station.reload_modules()
        except Exception as exc:
            messagebox.showerror("Erro", f"Falha ao recarregar ROIs: {exc}")
        self._refresh_roi_status()

    # ---------- Poll fila -> UI (main thread) ----------

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "preview":
                    cam_id, img = payload
                    self._last_preview[cam_id] = img
                    self._show_image(img, cam_id)
                elif kind == "cameras":
                    self._apply_camera_scan(payload)
                elif kind == "outcome":
                    self._render_outcome(payload)
                    self._set_busy(False)
                elif kind == "error":
                    self._set_verdict("error", "ERRO")
                    self.reason.configure(text=str(payload))
                    self._set_busy(False)
        except queue.Empty:
            pass
        self.after(POLL_MS, self._poll)

    def _render_outcome(self, outcome: InspectionOutcome | None) -> None:
        if outcome is None:
            self._set_verdict("none", "SEM FRAME")
            self.reason.configure(text="Nenhum frame capturado (fonte vazia ou camera offline).")
            return
        for cam_id, img in outcome.annotated.items():
            self._show_image(img, cam_id)
        self._n_total += 1
        if outcome.ok:
            self._n_ok += 1
            self._set_verdict("ok", "PECA OK")
            self.reason.configure(text="")
        else:
            self._n_nok += 1
            self._set_verdict("nok", "PECA COM ANOMALIA")
            self.reason.configure(text="\n".join(outcome.decision.reasons))
        self._update_stats()

    def _show_image(self, bgr, cam_id: str) -> None:
        label = self.image_labels.get(cam_id)
        if label is None:
            return
        # 1 camera usa o painel largo; varias dividem o espaco.
        target_w = DISPLAY_W if len(self.image_labels) == 1 else PANEL_W
        h, w = bgr.shape[:2]
        disp = cv2.resize(bgr, (target_w, int(h * target_w / w)))
        pil = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        img = ctk.CTkImage(light_image=pil, dark_image=pil, size=(disp.shape[1], disp.shape[0]))
        self._ctk_imgs[cam_id] = img
        label.configure(image=img, text="")

    # ---------- Fechamento ----------

    def _on_close(self) -> None:
        self._stop_preview()
        if self._preview_thread and self._preview_thread.is_alive():
            self._preview_thread.join(timeout=1)
        self.station.close()
        self.destroy()


def resolve_config(explicit: str | None, state: HMIState | None = None) -> str:
    """Decide qual station YAML abrir: -c > ultimo modo usado > padrao (ROI).

    O padrao e o modo ROI: ele funciona sem modelo treinado, enquanto o YOLO
    depende de um .onnx que pode nao existir ainda (ver docs/treino_yolo.md).
    """
    if explicit:
        return explicit
    saved = (state or HMIState()).get_config_path()
    if saved and Path(saved).exists():
        return saved
    if Path(DEFAULT_MODE_CONFIG).exists():
        return DEFAULT_MODE_CONFIG
    return "config/station.yaml"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="HMI da estacao de inspecao de hastes.")
    parser.add_argument(
        "-c", "--config", default=None,
        help="caminho do YAML (padrao: ultimo modo usado, ou o modo ROI)",
    )
    args = parser.parse_args(argv)
    app = InspectorHMI(resolve_config(args.config))
    app.mainloop()


if __name__ == "__main__":
    main()
