import unittest
from hashlib import sha256

from ztok import RankEntropyReader, entropy_ranks


class EntropyRankTests(unittest.TestCase):
    def round_trip(self, ranks, vocab_size):
        payload = entropy_ranks(ranks)
        reader = RankEntropyReader(payload)
        self.assertEqual([reader.read(vocab_size) for _ in ranks], ranks)
        reader.check_end()
        return payload

    def test_escape_wins_frequency_tie_in_first_seen_order(self):
        # Four distinct escapes tie with rank 7. The first symbol gets the
        # rounding remainder, and offsets 127 and 128 straddle a varint boundary.
        ranks = [32, 7, 159, 7, 160, 7, 2047, 7, 31]
        self.assertEqual(self.round_trip(ranks, 2048), bytes.fromhex(
            "000000000000009c0e0000000000000000000000000000000000000000000000"
            "c7039d0e05f79f8b0b8a007f8001df0f"
        ))

    def test_long_stream_without_escapes(self):
        text = "中文🙂e\u0301ß\n" * 4096
        ids = {char: i for i, char in enumerate(sorted(set(text)))}
        payload = self.round_trip([ids[char] for char in text], len(ids))
        # Pin the original wire format as well as the decoded ranks.
        self.assertEqual(sha256(payload).hexdigest(),
                         "b459a94a0a06221ab861a5221992b2ffbd05bfa2ac5adf6c746e87b77fe83b10")
