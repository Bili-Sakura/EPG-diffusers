__all__ = [
    "EPGPipeline",
    "EPGPipelineOutput",
    "EPGRepresentationKarrasScheduler",
    "EPGTransformer2DModel",
]

_IMPORTS = {
    "EPGTransformer2DModel": (".models.transformers", "EPGTransformer2DModel"),
    "EPGRepresentationKarrasScheduler": (".schedulers", "EPGRepresentationKarrasScheduler"),
    "EPGPipeline": (".pipelines.epg", "EPGPipeline"),
    "EPGPipelineOutput": (".pipelines.epg", "EPGPipelineOutput"),
}


def __getattr__(name):
    if name not in _IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _IMPORTS[name]
    import importlib
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
