"""reference_notes: GuitarSet's note_midi annotations as scoring reference."""
import jams
import pytest

from resono.data.datasets.guitarset import reference_notes


def _write_jams(path, strings):
    """strings: {data_source: [(time, duration, midi), ...]} -> a .jams file."""
    jam = jams.JAMS()
    jam.file_metadata.duration = 10.0
    for source, notes in strings.items():
        annotation = jams.Annotation(namespace="note_midi")
        annotation.annotation_metadata.data_source = str(source)
        for time, duration, midi in notes:
            annotation.append(time=time, duration=duration, value=midi, confidence=None)
        jam.annotations.append(annotation)
    jam.save(str(path))


def test_reference_notes_reads_string_onset_offset_and_pitch(tmp_path):
    path = tmp_path / "take.jams"
    _write_jams(path, {0: [(1.0, 0.5, 40.2)], 3: [(0.25, 0.25, 55.0), (2.0, 1.0, 57.0)]})
    assert reference_notes(path) == [
        (3, 0.25, 0.5, 55.0),
        (0, 1.0, 1.5, pytest.approx(40.2)),
        (3, 2.0, 3.0, 57.0),
    ]


def test_reference_notes_takes_the_string_from_data_source(tmp_path):
    # Annotations stored out of order still land on their own strings.
    path = tmp_path / "take.jams"
    _write_jams(path, {5: [(0.0, 1.0, 64.0)], 1: [(0.0, 1.0, 45.0)]})
    assert sorted(note[0] for note in reference_notes(path)) == [1, 5]


def test_reference_notes_of_a_real_track_when_available():
    from pathlib import Path
    path = Path("data/raw/guitarset/annotation/05_BN1-129-Eb_comp.jams")
    if not path.exists():
        pytest.skip("raw GuitarSet not downloaded")
    notes = reference_notes(path)
    assert len(notes) == 14 + 10 + 42 + 42 + 40
    assert {note[0] for note in notes} == {0, 1, 2, 3, 4}
    assert all(offset > onset for _, onset, offset, _ in notes)
