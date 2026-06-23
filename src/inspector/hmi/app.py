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
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import customtkinter as ctk
from PIL import Image

from ..config import load_config
from ..station import InspectionOutcome, Station

POLL_MS = 40
DISPLAY_W = 740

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

        self._queue: queue.Queue = queue.Queue(maxsize=4)
        self._preview_stop = threading.Event()
        self._preview_thread: threading.Thread | None = None
        self._busy = False
        self._ctk_img: ctk.CTkImage | None = None
        self._n_total = self._n_ok = self._n_nok = 0

        self._build_fonts()
        self._build_ui()
        self._refresh_roi_status()
        self._update_stats()
        self.after(POLL_MS, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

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

        cam = next(c for c in self.station.cfg.cameras if c.id == self.active_cam)
        src = "webcam" if cam.source.type == "camera" else "arquivo"
        self._section(side, "Camera")
        ctk.CTkLabel(side, text=f"{self.active_cam}  ·  {src}", font=self.f_body, text_color=INK).pack(
            anchor="w", padx=20
        )
        self.roi_status = ctk.CTkLabel(side, text="ROIs: —", font=self.f_body, text_color=SUBTLE)
        self.roi_status.pack(anchor="w", padx=20, pady=(4, 0))

        self._section(side, "Acoes")
        self.capture_btn = ctk.CTkButton(
            side, text="▶   Capturar e inspecionar", command=self._trigger_capture,
            height=52, font=self.f_btn, corner_radius=10,
            fg_color=PRIMARY, hover_color=PRIMARY_HOVER,
        )
        self.capture_btn.pack(fill="x", padx=20, pady=(0, 10))

        self.preview_btn = self._secondary_btn(side, "📷   Preview camera", self._toggle_preview)
        self.preview_btn.pack(fill="x", padx=20, pady=4)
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

        canvas = ctk.CTkFrame(main, fg_color=BG_APP, corner_radius=12)
        canvas.grid(row=1, column=0, sticky="nsew", padx=18, pady=4)
        canvas.grid_propagate(True)
        self.image_label = ctk.CTkLabel(
            canvas, text="Aperte  ▶ Capturar e inspecionar  para inspecionar uma peca",
            font=self.f_body, text_color=SUBTLE,
        )
        self.image_label.place(relx=0.5, rely=0.5, anchor="center")

        self.reason = ctk.CTkLabel(
            main, text="", font=self.f_body, text_color=NOK_C, wraplength=820, justify="left"
        )
        self.reason.grid(row=2, column=0, sticky="ew", padx=18, pady=(8, 18))

    # ---------- Helpers de estado ----------

    def _set_verdict(self, state: str, text: str) -> None:
        bg, fg = VERDICT.get(state, VERDICT["ready"])
        self.verdict.configure(text=text, fg_color=bg, text_color=fg)

    def _refresh_roi_status(self) -> None:
        ref = self.station.reference_dir(self.active_cam)
        if not ref:
            self.roi_status.configure(text="● camera sem rod_presence", text_color=SUBTLE)
            return
        from ..detection.roi_presence import has_config, load_rois

        if has_config(ref):
            try:
                _, rois = load_rois(ref)
                self.roi_status.configure(text=f"● ROIs: {len(rois)} configuradas", text_color=OK_C)
            except Exception:
                self.roi_status.configure(text="● rois.json invalido", text_color=NOK_C)
        else:
            self.roi_status.configure(text="● ROIs nao configuradas", text_color="#d97706")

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
        img = cv2.imread(path)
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
        src = self.station.sources[self.active_cam]
        while not self._preview_stop.is_set():
            frame = src.capture()
            if frame is None:
                break
            try:
                self._queue.put_nowait(("preview", frame.image))
            except queue.Full:
                pass

    def _stop_preview(self) -> None:
        self._preview_stop.set()
        self.preview_btn.configure(text="📷   Preview camera")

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
                    self._show_image(payload)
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
        img = outcome.annotated.get(self.active_cam)
        if img is not None:
            self._show_image(img)
        self._n_total += 1
        if outcome.ok:
            self._n_ok += 1
            self._set_verdict("ok", "✓  PECA OK")
            self.reason.configure(text="")
        else:
            self._n_nok += 1
            self._set_verdict("nok", "✗  PECA NOK")
            self.reason.configure(text="\n".join(outcome.decision.reasons))
        self._update_stats()

    def _show_image(self, bgr) -> None:
        h, w = bgr.shape[:2]
        scale = DISPLAY_W / w
        disp = cv2.resize(bgr, (DISPLAY_W, int(h * scale)))
        pil = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        self._ctk_img = ctk.CTkImage(light_image=pil, dark_image=pil, size=(disp.shape[1], disp.shape[0]))
        self.image_label.configure(image=self._ctk_img, text="")

    # ---------- Fechamento ----------

    def _on_close(self) -> None:
        self._stop_preview()
        if self._preview_thread and self._preview_thread.is_alive():
            self._preview_thread.join(timeout=1)
        self.station.close()
        self.destroy()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="HMI da estacao de inspecao de hastes.")
    parser.add_argument("-c", "--config", default="config/station.yaml", help="caminho do YAML")
    args = parser.parse_args(argv)
    app = InspectorHMI(args.config)
    app.mainloop()


if __name__ == "__main__":
    main()
