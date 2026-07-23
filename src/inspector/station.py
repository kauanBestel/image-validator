from __future__ import annotations

"""Orquestrador de alto nivel: monta a estacao a partir do config e inspeciona
uma peca por vez (modelo event-driven da HMI). Reusa fonte -> modulos ->
maquina de estados -> fusao -> log, exatamente como o batch da CLI.
"""

from pathlib import Path
from typing import Optional

import numpy as np

from .acquisition.base import Frame, FrameSource
from .config import SourceConfig, StationConfig
from .fusion.decision import Decision
from .hmi.display import annotate
from .io.result_logger import ResultLogger
from .modules.base import InspectionModule
from .pipeline.state_machine import Part, StationStateMachine


class Station:
    """Estacao viva: fontes abertas, pronta para capturar/inspecionar pecas."""

    def __init__(self, cfg: StationConfig):
        # Import tardio para evitar ciclo (main importa station? nao; mas mantem leve)
        from .config import merged_module_params
        from .main import build_module, build_source

        self.cfg = cfg
        self.sources: dict[str, FrameSource] = {}
        self.modules_by_camera: dict[str, list[InspectionModule]] = {}
        for cam in cfg.cameras:
            self.sources[cam.id] = build_source(cam)
            self.modules_by_camera[cam.id] = [
                build_module(m, merged_module_params(cfg, cam, m)) for m in cam.modules
            ]
        self.sm = StationStateMachine(self.modules_by_camera)
        self.logger = ResultLogger(cfg.output_dir, save_ok=cfg.save_ok)
        self._part_idx = 0
        self._opened = False

    # ---------- ciclo de vida ----------

    def open(self) -> None:
        for src in self.sources.values():
            src.open()
        self._opened = True

    def close(self) -> None:
        for src in self.sources.values():
            src.close()
        self._opened = False

    def __enter__(self) -> "Station":
        self.open()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def reload_modules(self) -> None:
        """Reconstroi os modulos (re-le rois.json) sem mexer nas cameras —
        usado depois que o operador edita as ROIs na HMI."""
        from .config import merged_module_params
        from .main import build_module

        self.modules_by_camera = {
            cam.id: [build_module(m, merged_module_params(self.cfg, cam, m)) for m in cam.modules]
            for cam in self.cfg.cameras
        }
        self.sm = StationStateMachine(self.modules_by_camera)

    @property
    def camera_ids(self) -> list[str]:
        return list(self.sources.keys())

    def reference_dir(self, camera_id: str) -> Optional[str]:
        """Diretorio de referencia (golden + rois.json) do modulo rod_presence
        desta camera, se houver — usado pelo botao 'Configurar ROIs'."""
        cam = next((c for c in self.cfg.cameras if c.id == camera_id), None)
        if cam and "rod_presence" in cam.modules:
            return self.cfg.inspections.get("rod_presence", {}).get("reference_dir")
        return None

    # ---------- Categorias / troca de peca ----------
    #
    # Uma "categoria" e uma pasta com golden + rois.json (uma peca calibrada).
    # As categorias vivem lado a lado sob o diretorio-base (o pai do
    # reference_dir atual, ex.: data/reference/). Trocar de categoria e trocar
    # a peca que a estacao inspeciona — reusa reload_modules() para reler tudo.

    def reference_base_dir(self) -> Optional[Path]:
        """Pasta que agrupa as categorias (pai do reference_dir de rod_presence)."""
        ref = self.cfg.inspections.get("rod_presence", {}).get("reference_dir")
        return Path(ref).parent if ref else None

    def current_category(self) -> Optional[str]:
        """Nome da categoria (peca) ativa, ou None se a estacao nao usa rod_presence."""
        ref = self.cfg.inspections.get("rod_presence", {}).get("reference_dir")
        return Path(ref).name if ref else None

    def list_categories(self) -> list[str]:
        """Categorias disponiveis: subpastas do diretorio-base (ordem alfabetica)."""
        base = self.reference_base_dir()
        if not base or not base.exists():
            return []
        return sorted(p.name for p in base.iterdir() if p.is_dir())

    def set_reference_dir(self, path: str | Path) -> None:
        """Troca a peca ativa para 'path' e recarrega os modulos (rele golden+rois).
        Nao levanta se a pasta ainda nao tiver rois.json — o modulo fica 'sem
        referencia' ate o operador configurar as ROIs."""
        self.cfg.inspections.setdefault("rod_presence", {})["reference_dir"] = str(path)
        self.reload_modules()

    def select_category(self, name: str) -> None:
        """Troca para uma categoria existente pelo nome (subpasta do diretorio-base)."""
        base = self.reference_base_dir()
        if base is None:
            raise RuntimeError("estacao sem rod_presence — nao ha categorias")
        self.set_reference_dir(base / name)

    def create_category(self, name: str) -> Path:
        """Cria uma nova categoria (pasta vazia sob o diretorio-base) e a ativa.
        Retorna o caminho criado. O operador ainda precisa configurar as ROIs."""
        base = self.reference_base_dir()
        if base is None:
            raise RuntimeError("estacao sem rod_presence — nao ha categorias")
        new_dir = base / name.strip()
        new_dir.mkdir(parents=True, exist_ok=True)
        self.set_reference_dir(new_dir)
        return new_dir

    # ---------- Fontes / troca de camera ----------

    def set_camera_source(self, camera_id: str, src_type: str, index: int = 0) -> None:
        """Troca a fonte de uma camera em runtime (ex.: webcam 0 -> 1, ou pasta
        de imagens -> webcam), sem tocar no YAML versionado. Fecha a fonte atual
        e abre a nova; se a nova falhar, reabre a anterior (rollback) e relanca
        o erro para o chamador avisar o operador."""
        from .main import build_source

        cam = next((c for c in self.cfg.cameras if c.id == camera_id), None)
        if cam is None:
            raise ValueError(f"camera desconhecida: {camera_id!r}")

        old_cfg = cam.source
        self.sources[camera_id].close()
        cam.source = SourceConfig(type=src_type, path=old_cfg.path, index=index)
        try:
            src = build_source(cam)
            src.open()
        except Exception:
            cam.source = old_cfg
            src = build_source(cam)
            src.open()
            self.sources[camera_id] = src
            raise
        self.sources[camera_id] = src

    # ---------- captura ----------

    def capture_frames(self) -> dict[str, Frame]:
        """Um disparo por camera (capturas simultaneas). Pode vir vazio/parcial."""
        frames: dict[str, Frame] = {}
        for cam_id, src in self.sources.items():
            f = src.capture()
            if f is not None:
                frames[cam_id] = f
        return frames

    # ---------- inspecao ----------

    def inspect(self, frames: dict[str, Frame], log: bool = True) -> "InspectionOutcome":
        """Roda a peca (frames -> maquina de estados -> fusao) e anota/loga."""
        self._part_idx += 1
        part = Part(part_id=f"part_{self._part_idx:04d}", frames=frames)
        decision = self.sm.process(part)
        annotated = {cid: annotate(fr, decision) for cid, fr in frames.items()}
        if log:
            self.logger.log(part.part_id, decision, annotated)
        return InspectionOutcome(part_id=part.part_id, decision=decision, annotated=annotated)

    def capture_and_inspect(self) -> Optional["InspectionOutcome"]:
        """Trigger completo: captura uma peca e inspeciona. None se nao houver frame."""
        frames = self.capture_frames()
        if not frames:
            return None
        return self.inspect(frames)

    def inspect_image(self, image: np.ndarray, camera_id: str, log: bool = False) -> "InspectionOutcome":
        """Inspeciona uma imagem avulsa do disco como se fosse desta camera
        ('Testar com imagem'). Por padrao nao loga (e um teste, nao uma peca)."""
        frame = Frame(image=image, camera_id=camera_id, source_id="teste")
        return self.inspect({camera_id: frame}, log=log)


class InspectionOutcome:
    """Resultado de inspecionar uma peca: id, decisao e imagens anotadas."""

    def __init__(self, part_id: str, decision: Decision, annotated: dict[str, np.ndarray]):
        self.part_id = part_id
        self.decision = decision
        self.annotated = annotated

    @property
    def ok(self) -> bool:
        return self.decision.ok
