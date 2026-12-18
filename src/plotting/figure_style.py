import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.config.study_config import StudyConfig
from src.domain.entities import UnlearningMethod

logger = logging.getLogger(__name__)

_TITLE_SIZE: float = 21.0
_TICK_SIZE: float = 14.0
_TITLE_MARGIN_INCHES: float = 0.14
_FRAME_WIDTH: float = 0.8
_TICK_LENGTH: float = 3.0


class FigureStyle:
    """
    Interface for the visual identity of the figures of the study: font,
    surface, method labels and colors, chart axes, and the title, so that
    every figure is rendered with a restrained and consistent style matching
    the companion projects.

    Attributes:
        config (StudyConfig): Configuration of the study, including report and style.

    Methods:
        label(method: UnlearningMethod) -> str:
            Returns the display label of a method.

        color(method: UnlearningMethod) -> str:
            Returns the color of a method.

        chart_axes(axes: Axes) -> None:
            Applies a thin full frame, recessive ticks, and grid to a chart.

        title_block(figure: Figure, axes: Axes, title: str) -> None:
            Draws the bold title at the top of a figure, centred on the plotting area.

        save(figure: Figure, path: Path) -> Path:
            Saves the figure with the configured resolution and returns its location.
    """

    def __init__(self, config: StudyConfig, font_family: str) -> None:
        self.config: StudyConfig = config
        plt.rcParams["font.family"] = font_family
        plt.rcParams["mathtext.fontset"] = "custom"
        for role in ("rm", "it", "bf", "sf", "cal", "tt"):
            plt.rcParams[f"mathtext.{role}"] = font_family
        logger.info(f"Figure style initialization completed. Font family: {font_family}.")

    def label(self, method: UnlearningMethod) -> str:
        return self.config.style.method_labels[self.config.style.plotted_methods.index(method.value)]

    def color(self, method: UnlearningMethod) -> str:
        return self.config.style.method_colors[self.config.style.plotted_methods.index(method.value)]

    def chart_axes(self, axes: Axes) -> None:
        style = self.config.style
        for side in ("top", "right", "left", "bottom"):
            axes.spines[side].set_color(style.frame)
            axes.spines[side].set_linewidth(_FRAME_WIDTH)
        axes.tick_params(colors=style.text_secondary, labelsize=_TICK_SIZE, length=_TICK_LENGTH, width=_FRAME_WIDTH)
        axes.grid(True, color=style.grid, linewidth=_FRAME_WIDTH)
        axes.set_axisbelow(True)

    def title_block(self, figure: Figure, axes: Axes, title: str) -> None:
        frame = axes.get_position()
        title_position = 1.0 - _TITLE_MARGIN_INCHES / figure.get_figheight()
        figure.text((frame.x0 + frame.x1) / 2.0, title_position, title, ha="center", va="top", fontsize=_TITLE_SIZE, fontweight="bold", color=self.config.style.text_primary)

    def save(self, figure: Figure, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=self.config.report.figure_dpi, facecolor=self.config.style.surface, metadata={"Software": None})
        plt.close(figure)
        logger.info(f"Figure successfully rendered. File: {path.name}.")
        return path
