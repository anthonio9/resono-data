"""Read EGDB label MIDI into per-string note events.

Each ``audio_label/{n}.midi`` is a type-1 file: track 0 carries tempo and
time signature, then six note tracks on channels 0-5, one per string,
**high E first**. That is the Guitar-TECHS order, so its
``TRACK_TO_STRING`` applies unchanged. Track names are absent or just
"1".."6", so the track index is the only source for the string.

Measured on sample files rather than taken from the paper:

* Tempo and resolution vary per file (504202-588235 us/beat; 220 or 480
  ticks/beat), so the tempo map is read rather than assumed.
* Note-offs come either as ``note_off`` or as ``note_on`` velocity 0, and a
  file can end with a note still open (clip 1, high E).
* No pitch bend or control messages: one pitch per note.

The paper (arXiv 2202.09907) says how the labels were made. Onsets came from
an onset detector run on each string's separate DI channel, matched to the
tablature and checked by hand, so they should be audio-accurate. No latency
correction is applied (contrast Guitar-TECHS's 23 ms); ``resono.data.align
measure`` is what checks that. Offsets are onset plus the *tablature*
duration, which the authors call less reliable. That is why
:func:`read_notes` keeps a string monophonic: a written duration can run
over the next note on the same string, and a string cannot sound two
pitches at once.
"""
from dataclasses import dataclass, field
from pathlib import Path

import mido

from resono.data.datasets.guitartechs.midi import (
    N_STRINGS,
    OPEN_STRING_MIDI,
    TRACK_TO_STRING,
    Note,
    _tempo_map,
    implausible_notes,
)

__all__ = [
    "N_STRINGS", "OPEN_STRING_MIDI", "TRACK_TO_STRING", "Note",
    "ParseStats", "read_notes", "implausible_notes",
]


@dataclass
class ParseStats:
    """What :func:`read_notes` had to repair, per file."""

    restruck: int = 0      # note_on at a pitch already sounding: closed and reopened
    truncated: int = 0     # cut short by the next note on the same string
    unterminated: int = 0  # still open at end of track; closed at file end
    dropped: int = 0       # zero length after repair
    extra_tracks: list[int] = field(default_factory=list)


def read_notes(path: Path, stats: ParseStats | None = None) -> list[Note]:
    """Parse one EGDB .midi into per-string notes, sorted by (start, string).

    Pass ``stats`` to collect counts of what had to be repaired.
    """
    stats = stats if stats is not None else ParseStats()
    midi = mido.MidiFile(str(path))
    seconds_at = _tempo_map(midi)
    file_end = midi.length

    notes: list[Note] = []
    for track_index, track in enumerate(midi.tracks[1:]):
        if track_index >= N_STRINGS:
            if any(m.type == "note_on" for m in track):
                stats.extra_tracks.append(track_index + 1)
            continue
        string = TRACK_TO_STRING[track_index]

        tick = 0
        open_notes: dict[int, int] = {}
        spans: list[tuple[float, float, int]] = []
        for message in track:
            tick += message.time
            if message.type == "note_on" and message.velocity > 0:
                if message.note in open_notes:
                    stats.restruck += 1
                    spans.append((seconds_at(open_notes[message.note]),
                                  seconds_at(tick), message.note))
                open_notes[message.note] = tick
            elif message.type == "note_off" or (
                message.type == "note_on" and message.velocity == 0
            ):
                start_tick = open_notes.pop(message.note, None)
                if start_tick is not None:
                    spans.append((seconds_at(start_tick), seconds_at(tick),
                                  message.note))
        for pitch, start_tick in open_notes.items():
            stats.unterminated += 1
            spans.append((seconds_at(start_tick), file_end, pitch))

        notes.extend(_monophonic(string, spans, stats))

    notes.sort(key=lambda n: (n.start, n.string))
    return notes


def _monophonic(
    string: int, spans: list[tuple[float, float, int]], stats: ParseStats
) -> list[Note]:
    """End each note no later than the next onset on its string."""
    spans.sort()
    out = []
    for i, (start, end, pitch) in enumerate(spans):
        if i + 1 < len(spans) and spans[i + 1][0] < end:
            end = spans[i + 1][0]
            stats.truncated += 1
        if end <= start:
            stats.dropped += 1
            continue
        out.append(Note(string, pitch, start, end))
    return out
