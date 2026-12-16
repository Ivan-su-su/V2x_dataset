from active_view_v0.config import dump_effective_config
from active_view_v0.dataset_scene import load_frozen_scene, resolve_scene


def test_load_frozen_scene_accepts_collector_effective_config_with_output(tmp_path):
    source_scene = resolve_scene("Town03/scene_0001")
    effective_config = dict(source_scene.config)
    effective_config["output"] = {
        "root": "./datasets/active_view_v0",
        "run_name": "town03_scene_0001",
    }
    path = tmp_path / "effective_config.yaml"
    dump_effective_config(effective_config, path)

    loaded_scene = load_frozen_scene(path)

    assert "output" not in loaded_scene.config
    assert loaded_scene.scene_hash == source_scene.scene_hash
    assert loaded_scene.source_hashes["effective_config.yaml"]
