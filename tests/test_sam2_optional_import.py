def test_sam2_component_import_is_lazy():
    import importlib

    mod = importlib.import_module("retracker.apps.components.sam2")
    assert hasattr(mod, "Sam2VideoSegmenter")

