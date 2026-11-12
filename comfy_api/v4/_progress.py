import math
import threading
import weakref
from dataclasses import dataclass

import comfy.utils
from comfy.cli_args import args
from comfy_api.internal.singleton import ProxiedSingleton
from comfy_api.latest import io
from comfy_execution.progress import get_progress_state
from comfy_execution.utils import ExecutionContext

from ._execution import running_node


@dataclass
class _Pass:
    bar: comfy.utils.ProgressBar
    # The value the pass began with.
    first: float
    # Whether a value given to the bar was above the one before it.
    rose: bool = False

    def over(self, value: float) -> bool:
        """Whether `value` begins another pass: after values that rose, it is back where they
        began, or below a total they reached."""
        bar = self.bar
        fell = self.rose and value < bar.current
        return fell and (value <= self.first or bar.current >= bar.total)


class Progress(ProxiedSingleton):
    def __init__(self):
        super().__init__()
        # ComfyUI's progress bar decides what is sent from what it sent before, so a node's
        # updates share one bar for one run of its prompt.
        self._run: weakref.ref | None = None
        self._passes: dict[ExecutionContext, _Pass] = {}
        self._passes_lock = threading.Lock()

    def _bar(
        self, node: ExecutionContext, value: float, total: float
    ) -> comfy.utils.ProgressBar:
        run = get_progress_state()
        with self._passes_lock:
            if self._run is None or self._run() is not run:
                self._run = weakref.ref(run)
                self._passes = {}
            shown = self._passes.get(node)
            # Another pass gets a bar of its own, as a node that makes a progress bar for each
            # pass would give it. ComfyUI's bar sends no value below the last it sent.
            if shown is None or shown.over(value):
                bar = comfy.utils.ProgressBar(total, node_id=node.node_id)
                shown = self._passes[node] = _Pass(bar, value)
            elif value > shown.bar.current:
                shown.rose = True
            return shown.bar

    async def update(
        self, value: float, total: float, preview: io.Image.Type | None = None
    ) -> None:
        """Show the running node's progress, and the first image of `preview` if given.

        The update goes through a progress bar of ComfyUI's own, kept for the node while it
        runs, so ComfyUI decides which updates it sends and to which clients: it does not send
        every small step, and shows a `value` above `total` as `total`. After values that rose,
        one that is back where they began, or below a `total` they reached, starts a new pass,
        as a new progress bar would. No other `value` below the last one shown is shown, unless
        it has a `preview`. Raises
        `InterruptProcessingException` if the user cancelled the prompt, and `RuntimeError`
        unless made while the node runs, from its `execute` or a function it calls. Raises
        `ValueError` if `value` or `total` is not a finite number, which a browser cannot read.
        """
        from comfy.model_management import throw_exception_if_processing_interrupted

        node = running_node()
        throw_exception_if_processing_interrupted()
        if not (math.isfinite(value) and math.isfinite(total)):
            raise ValueError(
                f"progress must be finite numbers, not {value!r} of {total!r}"
            )
        image = None
        if preview is not None:
            from latent_preview import preview_to_image

            # Drop alpha: the server cannot encode an RGBA image as JPEG.
            rgb = preview_to_image(preview[0, ..., :3], do_scale=False)
            image = ("JPEG", rgb, args.preview_size)
        self._bar(node, value, total).update_absolute(value, total, image)
