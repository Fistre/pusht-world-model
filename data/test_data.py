"""CPU checks for the offline RGB, transition, label, and view formats."""

import argparse
import json
import tarfile

import numpy as np
import pytest
import torch

from data.codec import FrameCodec, LATENT_SHAPE, weight_path
from data.encode_frames import FrameSources, encode, load_index, merge, read_locations
from data.pack_views import pack
from data.prepare_episodes import LABEL_FILES, fold, prepare
from data.prepare_views import prepare as prepare_views
from data.targets import JointTargets, archived_peak_ranks


def seed_for(split):
    return next(seed for seed in range(100) if fold(seed) == split)


def export(root, episodes, coverage, *, offset=0, actions=None):
    root.mkdir()
    n = sum(episode["steps"] for episode in episodes)
    f = n + len(episodes)
    rgb = np.zeros((f, 224, 224, 3), dtype=np.uint8)
    for i, image in enumerate(rgb):
        image[12 + i:24 + i, 44:74, :] = i + offset + 1
    np.save(root / "rgb.npy", rgb)
    if actions is None:
        actions = np.zeros((n, 2), dtype=np.float32)
    np.savez(root / "signals.npz", actions=actions, coverage=np.array(coverage, dtype=np.float32))
    manifest = root / "export.json"
    manifest.write_text(json.dumps(dict(action_protocol="relative32_v1", rgb="rgb.npy",
                                        labels="signals.npz", episodes=episodes)))
    return manifest


def test_decision_arrival_and_split_labels(tmp_path):
    train, validation, blind = map(seed_for, range(3))
    episodes = [dict(seed=train, steps=4, terminal=True, bc=True),
                dict(seed=train, steps=1, terminal=False),
                dict(seed=validation, steps=1, terminal=False),
                dict(seed=blind, steps=1, terminal=False)]
    actions = np.arange(14, dtype=np.float32).reshape(7, 2) / 16 - .5
    coverage = [0, .25, .25, .63, .99, .32, .62, .0, .0, .2, .4]
    manifest = export(tmp_path / "source", episodes, coverage, actions=actions)
    data, labels = tmp_path / "data", tmp_path / "labels"
    stats = prepare(manifest, data, labels)
    assert stats["split_rows"] == dict(train=5, validation=1, blind=1)
    assert stats["bc_rows"] == dict(train=4, validation=0, blind=0)
    with np.load(data / "rows.npz", allow_pickle=False) as rows:
        np.testing.assert_array_equal(rows["obs"], [0, 1, 2, 3, 5, 7, 9])
        np.testing.assert_array_equal(rows["nxt"], [1, 2, 3, 4, 6, 8, 10])
        np.testing.assert_array_equal(rows["actions"], actions)
        np.testing.assert_array_equal(rows["terminal"], [0, 0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(rows["collection_cut"], [0, 0, 0, 0, 1, 1, 1])
        assert rows["coverage_kind"][4] == 2
        joint = JointTargets(rows, archived_peak_ranks(labels / LABEL_FILES[0]))
        decision = joint.get(np.array([0, 3, 4]))
        arrival = joint.get(np.array([3]), arrival=True)
        np.testing.assert_allclose(decision["reward"][0, :4], [0, .1, 0, .2])
        np.testing.assert_allclose(decision["action"][0, :4], actions[:4])
        np.testing.assert_allclose(arrival["reward"][0, 0], .7)
        assert arrival["done"][0, 0] == 1 and not arrival["action_mask"].any()
        assert not decision["action_mask"][2].any() and decision["done"][2, 0] == 0
    for filename, ids in zip(LABEL_FILES, ([0, 1, 2, 3, 4], [5], [6]), strict=True):
        with np.load(labels / filename, allow_pickle=False) as peaks:
            np.testing.assert_array_equal(peaks["row"], ids)


def test_multi_source_shortest_demonstration_and_whole_episode_budget(tmp_path):
    train, validation, blind = map(seed_for, range(3))
    for folder, start_value, episodes in (
        ("first", 0, [dict(seed=train, steps=3, terminal=True, bc=True),
                      dict(seed=validation, steps=2, terminal=True)]),
        ("second", 100, [dict(seed=train, steps=2, terminal=True),
                         dict(seed=validation, steps=2, terminal=True),
                         dict(seed=blind, steps=1, terminal=True)]),
    ):
        coverage = [c for ep in episodes for c in [0] * ep["steps"] + [.99]]
        export(tmp_path / folder, episodes, coverage, offset=start_value)
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(
        dict(sources=["first/export.json", "second/export.json"],
             demonstrations=dict(step_budget=dict(train=1, validation=1, blind=0), seed=11))))
    data = tmp_path / "replay"
    stats = prepare(manifest, data)
    assert stats["split_rows"] == dict(train=5, validation=4, blind=1)
    assert stats["bc_rows"] == dict(train=2, validation=2, blind=0)
    with np.load(data / "rows.npz", allow_pickle=False) as rows:
        np.testing.assert_array_equal(rows["episode"][rows["bc"]], [1, 1, 2, 2])
    source, ref, files = read_locations(data)
    np.testing.assert_array_equal(ref[[6, 7]], [6, 0])
    source_reader = FrameSources(files, source, ref)
    rgb = source_reader.get(source[[6, 7]], ref[[6, 7]])
    np.testing.assert_array_equal(rgb.max(axis=(1, 2, 3)), [7, 101])


@pytest.mark.parametrize(("episode", "coverage", "actions", "match"), [
    (dict(steps=1, terminal=True), [0, .95], None, "strict post-step success"),
    (dict(steps=2, terminal=True), [0, .99, .99], None, "strict post-step success"),
    (dict(steps=1, terminal=False, truncated=True), [0, .95], None, "truncated conflicts"),
    (dict(steps=1, terminal=False, collection_cut=False), [0, .95], None, "collection_cut conflicts"),
    (dict(steps=1, terminal=False), [0, .95], np.array([[2., 0.]]), "relative32 actions"),
    (dict(steps=1, terminal=False), [0, .95], np.array([[0., np.nan]]), "relative32 actions"),
    (dict(steps=1, terminal=False), [0, np.inf], None, "coverage values"),
])
def test_invalid_exports_fail_before_writing(tmp_path, episode, coverage, actions, match):
    manifest = export(tmp_path / "source", [dict(seed=0, **episode)], coverage, actions=actions)
    destination = tmp_path / "replay"
    with pytest.raises(ValueError, match=match):
        prepare(manifest, destination)
    assert not destination.exists()


def test_unknown_coverage_marks_only_unambiguous_rewards(tmp_path):
    spec = [dict(seed=seed_for(0), steps=3, terminal=True)]
    manifest = export(tmp_path / "source", spec, [np.nan, .1, np.nan, np.nan])
    data = tmp_path / "replay"
    prepare(manifest, data)
    with np.load(data / "rows.npz", allow_pickle=False) as rows:
        recovered = archived_peak_ranks(data / LABEL_FILES[0])
        np.testing.assert_array_equal(rows["coverage_kind"], [0, 1, 0, 2])
        np.testing.assert_array_equal(recovered["peak_lo"], [0, 0, 5])
        np.testing.assert_array_equal(recovered["peak_hi"], [5, 5, 5])
        observed = JointTargets(rows).get(np.arange(3), arrival=True)
        bounded = JointTargets(rows, recovered).get(np.arange(3), arrival=True)
        np.testing.assert_array_equal(observed["reward_mask"][:, 0], [True, False, False])
        np.testing.assert_array_equal(bounded["reward_mask"][:, 0], [False, False, False])
        np.testing.assert_array_equal(bounded["done"][:, 0], [0, 0, 1])


def test_success_on_the_time_limit_has_both_end_flags(tmp_path):
    frames = np.lib.format.open_memmap(tmp_path / "rgb.npy", mode="w+", dtype=np.uint8,
                                       shape=(301, 224, 224, 3))
    del frames
    coverage = np.zeros(301, np.float32)
    coverage[-1] = .99
    np.savez(tmp_path / "signals.npz", actions=np.zeros((300, 2), np.float32), coverage=coverage)
    spec = dict(seed=seed_for(0), steps=300, terminal=True, truncated=True, collection_cut=False)
    manifest = tmp_path / "export.json"
    manifest.write_text(json.dumps(dict(action_protocol="relative32_v1", rgb="rgb.npy",
                                        labels="signals.npz", episodes=[spec])))
    replay = tmp_path / "replay"
    prepare(manifest, replay)
    with np.load(replay / "rows.npz", allow_pickle=False) as rows:
        np.testing.assert_array_equal(np.flatnonzero(rows["terminal"] | rows["truncated"]), [299])
        assert rows["terminal"][-1] and rows["truncated"][-1] and not rows["collection_cut"].any()
        np.testing.assert_equal(rows["nxt"][-1], 300)


def test_views_use_train_frames_and_pack(tmp_path):
    spec = [dict(seed=seed_for(0), steps=1, terminal=False),
            dict(seed=seed_for(2), steps=1, terminal=False)]
    manifest = export(tmp_path / "source", spec, [0, .95, 0, 0])
    data, views = tmp_path / "replay", tmp_path / "views"
    prepare(manifest, data)

    class TestCodec:
        def encode_rgb(self, rgb):
            out = torch.zeros((len(rgb), *LATENT_SHAPE), dtype=torch.float16)
            out[:, 0] = torch.from_numpy(rgb[:, ::8, ::8, 0].copy())
            return out

    prepare_views(data, views, range(1, 8), TestCodec(), 3)
    np.testing.assert_array_equal(np.load(views / "train_frame_ids.npy"), [0, 1])
    assert not np.array_equal(np.load(views / "view_1.npy"), np.load(views / "view_2.npy"))
    archive = tmp_path / "views.tar"
    result = pack(views, archive)
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == set(result["members"])
    assert len(result["members"]) == 8


def test_public_wan_cpu_encode_and_decode(tmp_path):
    checkpoint = weight_path()
    if not checkpoint.is_file():
        pytest.skip("Set WAN_VAE_WEIGHTS to the public Wan2.1 VAE checkpoint")
    spec = [dict(seed=seed_for(0), steps=1, terminal=False)]
    manifest = export(tmp_path / "source", spec, [0, .1], offset=200)
    data = tmp_path / "replay"
    prepare(manifest, data)
    src, refs, files, folder = load_index(data, 1, checkpoint)
    folder.mkdir()
    shards = [(i, i + 1, folder / f"{i}.npy") for i in range(len(refs))]
    args = argparse.Namespace(part=0, parts=1, device="cpu", vae=checkpoint, micro_batch=1, batch_frames=1)
    encode(args, src, refs, files, shards)
    merge(data / "frames.npy", len(refs), shards)
    latents = np.load(data / "frames.npy", allow_pickle=False)
    assert latents.shape == (2, *LATENT_SHAPE) and latents.dtype == np.float16
    assert np.isfinite(latents).all() and not np.array_equal(latents[0], latents[1])
    decoded = FrameCodec("cpu", micro_batch=1, weight=checkpoint).decode_rgb(latents[:1])
    assert decoded.shape == (1, 224, 224, 3) and decoded.dtype == np.uint8
