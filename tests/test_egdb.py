"""Tests for EGDB MIDI parsing and partitioning, on synthetic files."""
import json

import mido
import numpy as np
import pytest

from resono.data.datasets.egdb.midi import ParseStats, read_notes
from resono.data.datasets.egdb.partition import partition

TICKS = 220
TEMPO = 500000          # 0.5 s per beat, so 1 tick = 0.5 / 220 s
SECONDS_PER_TICK = TEMPO / 1e6 / TICKS


def write_midi(path, strings: dict[int, list[tuple]]):
    """strings maps *file track* (1 = high e … 6 = low E) to message tuples
    (kind, note, absolute_tick), kind in {'on', 'off', 'on0'}."""
    midi = mido.MidiFile(type=1, ticks_per_beat=TICKS)
    meta = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=TEMPO, time=0)])
    midi.tracks.append(meta)
    for track_number in range(1, 7):
        track = mido.MidiTrack()
        last = 0
        for kind, note, tick in strings.get(track_number, []):
            if kind == "on":
                message = mido.Message("note_on", note=note, velocity=90)
            elif kind == "on0":
                message = mido.Message("note_on", note=note, velocity=0)
            else:
                message = mido.Message("note_off", note=note, velocity=0)
            track.append(message.copy(time=tick - last,
                                      channel=track_number - 1))
            last = tick
        midi.tracks.append(track)
    midi.save(str(path))
    return path


def test_high_e_track_is_resono_string_5(tmp_path):
    path = write_midi(tmp_path / "a.midi", {
        1: [("on", 64, 0), ("off", 64, 220)],
        6: [("on", 40, 0), ("off", 40, 220)],
    })
    notes = read_notes(path)
    assert {(n.string, n.midi) for n in notes} == {(5, 64), (0, 40)}
    assert notes[0].end == pytest.approx(220 * SECONDS_PER_TICK)


def test_velocity_zero_note_on_ends_a_note(tmp_path):
    path = write_midi(tmp_path / "a.midi", {3: [("on", 55, 0), ("on0", 55, 110)]})
    (note,) = read_notes(path)
    assert note.string == 3
    assert note.end == pytest.approx(110 * SECONDS_PER_TICK)


def test_overlapping_tab_durations_are_cut_at_the_next_onset(tmp_path):
    # A written duration that runs into the next note on the same string.
    path = write_midi(tmp_path / "a.midi", {
        4: [("on", 57, 0), ("on", 59, 100), ("off", 57, 200), ("off", 59, 300)],
    })
    stats = ParseStats()
    first, second = read_notes(path, stats)
    assert first.end == pytest.approx(100 * SECONDS_PER_TICK)
    assert second.start == pytest.approx(100 * SECONDS_PER_TICK)
    assert stats.truncated == 1


def test_restrike_without_note_off_gives_two_notes(tmp_path):
    path = write_midi(tmp_path / "a.midi", {
        5: [("on", 45, 0), ("on", 45, 100), ("off", 45, 200)],
    })
    stats = ParseStats()
    notes = read_notes(path, stats)
    assert [round(n.start / SECONDS_PER_TICK) for n in notes] == [0, 100]
    assert stats.restruck == 1


def test_unterminated_note_runs_to_file_end(tmp_path):
    path = write_midi(tmp_path / "a.midi", {
        1: [("on", 69, 0)],
        2: [("on", 64, 0), ("off", 64, 440)],
    })
    stats = ParseStats()
    notes = read_notes(path, stats)
    hanging = next(n for n in notes if n.string == 5)
    assert hanging.end == pytest.approx(440 * SECONDS_PER_TICK)
    assert stats.unterminated == 1


def _cache(tmp_path, clips):
    root = tmp_path / "cache" / "egdb"
    root.mkdir(parents=True)
    for clip in clips:
        np.save(root / f"{clip:03d}-audio.npy", np.zeros(4, np.float32))
    return tmp_path / "cache"


def test_default_partition_puts_everything_in_train(tmp_path):
    cache = _cache(tmp_path, [1, 215, 216, 240])
    partition(cache, tmp_path / "parts")
    split = json.loads((tmp_path / "parts" / "egdb.json").read_text())
    assert split == {"train": ["001", "215", "216", "240"], "valid": [], "test": []}


def test_official_partition_holds_out_216_onward(tmp_path):
    cache = _cache(tmp_path, [1, 99, 215, 216, 240])
    partition(cache, tmp_path / "parts", official=True)
    split = json.loads((tmp_path / "parts" / "egdb.json").read_text())
    assert split["train"] == ["001", "099", "215"]
    assert split["valid"] == split["test"] == ["216", "240"]
