"""GroovaMusic for ComfyUI. No model imports at discovery time."""


async def comfy_entrypoint():
    from comfy_api.latest import ComfyExtension

    class GroovaExtension(ComfyExtension):
        async def get_node_list(self):
            from .nodes import Loader, Generate, Options, Diagnostics, Release
            return [Loader, Generate, Options, Diagnostics, Release]

    return GroovaExtension()
