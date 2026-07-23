from __future__ import annotations

"""Editor visual de ROIs (customtkinter + tkinter.Canvas).

O operador abre a imagem golden (peca OK) e marca, arrastando o mouse, uma ROI
por haste. Ajusta o threshold de cada ROI e salva em <reference_dir>/rois.json.
Portado do MVP Valid_Test; persistencia unificada em detection.roi_presence.
"""

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import customtkinter as ctk
from PIL import Image, ImageTk

from ..detection.roi_presence import (
    DEFAULT_THRESHOLD,
    ROI,
    config_path,
    load_rois,
    save_rois,
)
from ..io.imageio import imread

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_W, MAX_H = 900, 680


class ROIEditor(ctk.CTkToplevel):
    def __init__(self, parent, reference_dir: str):
        super().__init__(parent)
        self.title("Editor de ROIs — marcar posicoes das hastes")
        self.geometry("1240x780")
        self.transient(parent)
        self.grab_set()

        self.reference_dir = Path(reference_dir)
        self.reference_image_name = ""
        self.cv_image = None
        self.scale = 1.0
        self.tk_image = None

        self.rois: list[ROI] = []
        self.selected = -1
        self._next_id = 1

        self._dragging = False
        self._start = None
        self._cur = None

        self._build_ui()
        self._load_existing()

    # ---------- UI ----------

    def _build_ui(self) -> None:
        left = ctk.CTkFrame(self, width=300)
        left.pack(side="left", fill="y", padx=10, pady=10)

        ctk.CTkLabel(left, text="Imagem golden", font=("", 15, "bold")).pack(anchor="w", padx=12, pady=(10, 2))
        self.ref_label = ctk.CTkLabel(left, text="(nenhuma)", text_color="gray")
        self.ref_label.pack(anchor="w", padx=12)
        ctk.CTkButton(left, text="Selecionar imagem...", command=self._select_image).pack(fill="x", padx=12, pady=(4, 12))

        ctk.CTkLabel(left, text="ROIs marcadas", font=("", 13, "bold")).pack(anchor="w", padx=12)
        self.listbox = tk.Listbox(left, height=12, activestyle="none",
                                  bg="#f3f4f6", fg="#1f2937",
                                  selectbackground="#2563eb", selectforeground="white",
                                  highlightthickness=0, borderwidth=0, relief="flat")
        self.listbox.pack(fill="x", padx=12, pady=4)
        self.listbox.bind("<<ListboxSelect>>", self._on_listbox)

        box = ctk.CTkFrame(left)
        box.pack(fill="x", padx=12, pady=8)
        ctk.CTkLabel(box, text="ROI selecionada", font=("", 12, "bold")).pack(anchor="w", padx=8, pady=(6, 2))

        ctk.CTkLabel(box, text="ID:").pack(anchor="w", padx=8)
        self.id_var = ctk.StringVar()
        id_entry = ctk.CTkEntry(box, textvariable=self.id_var)
        id_entry.pack(fill="x", padx=8, pady=(0, 6))
        id_entry.bind("<Return>", lambda e: self._apply_id())
        id_entry.bind("<FocusOut>", lambda e: self._apply_id())

        self.thr_label = ctk.CTkLabel(box, text=f"Threshold: {DEFAULT_THRESHOLD:.2f}")
        self.thr_label.pack(anchor="w", padx=8)
        self.thr_slider = ctk.CTkSlider(box, from_=0.1, to=0.95, command=self._on_threshold)
        self.thr_slider.set(DEFAULT_THRESHOLD)
        self.thr_slider.pack(fill="x", padx=8, pady=(0, 6))

        ctk.CTkButton(box, text="Remover ROI", fg_color="#b91c1c", hover_color="#991b1b",
                      command=self._delete_selected).pack(fill="x", padx=8, pady=(0, 8))

        ctk.CTkButton(left, text="💾  Salvar rois.json", command=self._save).pack(fill="x", padx=12, pady=(8, 4))
        ctk.CTkButton(left, text="Fechar sem salvar", fg_color="gray", command=self.destroy).pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(left, text="Arraste sobre cada haste para criar.\nClique numa ROI para selecionar.\nThreshold menor = mais tolerante.",
                     text_color="gray", justify="left", font=("", 11)).pack(anchor="w", padx=12, pady=(12, 0))

        right = ctk.CTkFrame(self)
        right.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)
        self.canvas = tk.Canvas(right, bg="#e5e7eb", cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<Button-1>", self._mouse_down)
        self.canvas.bind("<B1-Motion>", self._mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._mouse_up)
        self.bind("<Delete>", lambda e: self._delete_selected())

    # ---------- Carga ----------

    def _load_existing(self) -> None:
        if config_path(self.reference_dir).exists():
            try:
                ref_name, rois = load_rois(self.reference_dir)
            except Exception as exc:
                messagebox.showerror("Erro", f"Falha ao ler rois.json: {exc}", parent=self)
                return
            if ref_name and (self.reference_dir / ref_name).exists():
                self._load_image(ref_name)
                self.rois = rois
                self._next_id = self._compute_next_id()
                self._refresh()
            return
        # Sem config: sugere a primeira imagem do diretorio.
        candidates = sorted(p for p in self.reference_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if candidates:
            self._load_image(candidates[0].name)

    def _compute_next_id(self) -> int:
        used = set()
        for r in self.rois:
            if r.id.startswith("haste_"):
                try:
                    used.add(int(r.id.split("_", 1)[1]))
                except ValueError:
                    pass
        n = 1
        while n in used:
            n += 1
        return n

    # ---------- Imagem ----------

    def _select_image(self) -> None:
        path = filedialog.askopenfilename(
            initialdir=str(self.reference_dir), parent=self,
            title="Selecione a imagem golden (peca OK)",
            filetypes=[("Imagens", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")],
        )
        if not path:
            return
        p = Path(path)
        if p.parent.resolve() != self.reference_dir.resolve():
            messagebox.showerror("Erro", f"A imagem precisa estar dentro de\n{self.reference_dir}", parent=self)
            return
        self._load_image(p.name)
        if self.rois and messagebox.askyesno("Limpar ROIs?", "Trocou a golden. Limpar ROIs existentes?", parent=self):
            self.rois = []
            self._next_id = 1
        self._refresh()

    def _load_image(self, name: str) -> None:
        img = imread(self.reference_dir / name)
        if img is None:
            messagebox.showerror("Erro", f"Falha ao carregar {name}", parent=self)
            return
        self.cv_image = img
        self.reference_image_name = name
        self.ref_label.configure(text=name)

        h, w = img.shape[:2]
        self.scale = min(MAX_W / w, MAX_H / h, 1.0)
        dw, dh = int(w * self.scale), int(h * self.scale)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize((dw, dh), Image.BILINEAR)
        self.tk_image = ImageTk.PhotoImage(pil)
        self.canvas.configure(width=dw, height=dh)
        self._refresh()

    def _to_orig(self, x, y):
        return int(x / self.scale), int(y / self.scale)

    def _to_disp(self, x, y):
        return int(x * self.scale), int(y * self.scale)

    # ---------- Mouse ----------

    def _mouse_down(self, e) -> None:
        if self.cv_image is None:
            return
        ox, oy = self._to_orig(e.x, e.y)
        for i, r in enumerate(self.rois):
            if r.x <= ox <= r.x + r.w and r.y <= oy <= r.y + r.h:
                self._select(i)
                return
        self._dragging = True
        self._start = (e.x, e.y)
        self._cur = (e.x, e.y)

    def _mouse_drag(self, e) -> None:
        if self._dragging:
            self._cur = (e.x, e.y)
            self._draw()

    def _mouse_up(self, e) -> None:
        if not self._dragging:
            return
        self._dragging = False
        (x0, y0), (x1, y1) = self._start, (e.x, e.y)
        self._start = self._cur = None
        ox0, oy0 = self._to_orig(min(x0, x1), min(y0, y1))
        ox1, oy1 = self._to_orig(max(x0, x1), max(y0, y1))
        w, h = ox1 - ox0, oy1 - oy0
        if w < 5 or h < 5:
            self._refresh()
            return
        self.rois.append(ROI(id=f"haste_{self._next_id}", x=ox0, y=oy0, w=w, h=h, threshold=DEFAULT_THRESHOLD))
        self._next_id += 1
        self.selected = len(self.rois) - 1
        self._refresh()

    # ---------- Selecao / props ----------

    def _select(self, i: int) -> None:
        if 0 <= i < len(self.rois):
            self.selected = i
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(i)
            self._sync_props()
            self._draw()

    def _on_listbox(self, _e) -> None:
        sel = self.listbox.curselection()
        if sel:
            self._select(sel[0])

    def _sync_props(self) -> None:
        if not (0 <= self.selected < len(self.rois)):
            self.id_var.set("")
            self.thr_slider.set(DEFAULT_THRESHOLD)
            self.thr_label.configure(text=f"Threshold: {DEFAULT_THRESHOLD:.2f}")
            return
        r = self.rois[self.selected]
        self.id_var.set(r.id)
        self.thr_slider.set(r.threshold)
        self.thr_label.configure(text=f"Threshold: {r.threshold:.2f}")

    def _apply_id(self) -> None:
        if not (0 <= self.selected < len(self.rois)):
            return
        new_id = self.id_var.get().strip()
        if not new_id:
            return
        if any(i != self.selected and r.id == new_id for i, r in enumerate(self.rois)):
            messagebox.showwarning("ID em uso", f"'{new_id}' ja esta em uso.", parent=self)
            self.id_var.set(self.rois[self.selected].id)
            return
        self.rois[self.selected].id = new_id
        self._refresh()

    def _on_threshold(self, value) -> None:
        self.thr_label.configure(text=f"Threshold: {float(value):.2f}")
        if 0 <= self.selected < len(self.rois):
            self.rois[self.selected].threshold = round(float(value), 2)

    def _delete_selected(self) -> None:
        if 0 <= self.selected < len(self.rois):
            del self.rois[self.selected]
            self.selected = -1
            self._refresh()

    # ---------- Render ----------

    def _refresh(self) -> None:
        self.listbox.delete(0, tk.END)
        for r in self.rois:
            self.listbox.insert(tk.END, f"{r.id}  ({r.w}x{r.h})")
        if 0 <= self.selected < len(self.rois):
            self.listbox.selection_set(self.selected)
        self._sync_props()
        self._draw()

    def _draw(self) -> None:
        self.canvas.delete("all")
        if self.tk_image is None:
            return
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)
        for i, r in enumerate(self.rois):
            x0, y0 = self._to_disp(r.x, r.y)
            x1, y1 = self._to_disp(r.x + r.w, r.y + r.h)
            color = "#f59e0b" if i == self.selected else "#22c55e"
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2 + (i == self.selected))
            self.canvas.create_text(x0 + 4, y0 + 4, anchor=tk.NW, text=r.id, fill=color, font=("Arial", 9, "bold"))
        if self._dragging and self._start and self._cur:
            self.canvas.create_rectangle(*self._start, *self._cur, outline="#3b82f6", width=2, dash=(4, 2))

    # ---------- Salvar ----------

    def _save(self) -> None:
        if not self.reference_image_name:
            messagebox.showerror("Erro", "Selecione uma imagem golden primeiro.", parent=self)
            return
        if not self.rois and not messagebox.askyesno("Sem ROIs", "Nenhuma ROI. Salvar assim mesmo?", parent=self):
            return
        save_rois(self.reference_dir, self.reference_image_name, self.rois)
        messagebox.showinfo("Salvo", f"{len(self.rois)} ROIs salvas em\n{config_path(self.reference_dir)}", parent=self)
        self.destroy()
