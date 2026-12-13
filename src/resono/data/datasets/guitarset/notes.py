"""GuitarSet's note annotations, as the transcription papers score against.

The cache's frame labels come from the per-string ``pitch_contour``
annotations (see preprocess.extract_pitch_note_arrays_jams): voicing and
pitch follow the contour, which can end before or after the annotated note
and bends within it. TabCNN (Wiggins & Kim, ISMIR 2019) and FretNet
(Cwitkowitz et al., ICASSP 2023) instead score against the ``note_midi``
annotations: one onset, offset and pitch per note. reference_notes reads
those, so an evaluation can use the same reference as the papers.
"""
from pathlib import Path

import jams


def reference_notes(jams_path: Path) -> list[tuple[int, float, float, float]]:
    """(string, onset s, offset s, MIDI pitch) for every annotated note.

    The string index is the annotation's ``data_source`` (0 = low E), the
    same order as the pitch_contour annotations the cache's string axis
    comes from. The MIDI pitch is GuitarSet's continuous value (e.g. 46.08),
    not rounded. Notes are sorted by onset.
    """
    jam = jams.load(str(jams_path))
    notes = []
    for annotation in jam.annotations["note_midi"]:
        string = int(annotation.annotation_metadata.data_source)
        for note in annotation.data:
            onset = float(note.time)
            notes.append((string, onset, onset + float(note.duration), float(note.value)))
    return sorted(notes, key=lambda note: (note[1], note[0]))
