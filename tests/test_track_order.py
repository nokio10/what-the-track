import ast
import random
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "game"))

from track_order import (  # noqa: E402
    _question_artist,
    avoid_adjacent_artists,
    mix_player_questions,
    player_blocks,
)


def track(track_id):
    return f"https://music.yandex.ru/track/{track_id}"


class TrackOrderTests(unittest.TestCase):
    def test_blocks_are_assigned_before_deduplication(self):
        urls = [track(i) for i in (1, 2, 1, 3)]
        self.assertEqual(player_blocks(urls, 2), {"1": 0, "2": 0, "3": 1})

    def test_validation(self):
        for count in (-1, True, 2.5, "2", None):
            with self.subTest(count=count), self.assertRaises(ValueError):
                player_blocks([], count)
        cases = [
            ([track(1)], 2),
            ([], 2),
            (["https://music.yandex.ru/album/1"] * 2, 2),
        ]
        for urls, count in cases:
            with self.subTest(urls=urls), self.assertRaises(ValueError):
                player_blocks(urls, count)

    def test_disabled(self):
        self.assertEqual(player_blocks(["anything"], 0), {})

    def test_preserves_questions_and_avoids_neighbours(self):
        for sizes in [(5, 5, 5), (4, 2, 1), (1, 1), (0, 3, 3), (2, 1, 1)]:
            groups = [[{"id": f"{p}-{i}"} for i in range(n)] for p, n in enumerate(sizes)]
            expected = sorted(q["id"] for g in groups for q in g)
            for seed in range(30):
                with self.subTest(sizes=sizes, seed=seed):
                    result, repeats = mix_player_questions(groups, random.Random(seed))
                    self.assertEqual(sorted(q["id"] for q in result), expected)
                    self.assertEqual(repeats, 0)
                    owners = [q["id"].split("-")[0] for q in result]
                    self.assertTrue(all(a != b for a, b in zip(owners, owners[1:])))

    def test_unavoidable_repeats_do_not_drop_questions(self):
        groups = [[{"id": i} for i in range(5)], [{"id": 9}]]
        result, repeats = mix_player_questions(groups, random.Random(1))
        self.assertEqual(len(result), 6)
        self.assertEqual(repeats, 3)

    def test_empty(self):
        self.assertEqual(mix_player_questions([[], []]), ([], 0))

    def test_question_artist_extraction(self):
        self.assertEqual(_question_artist({"track_meta": "Кино - Группа крови"}), "кино")
        self.assertEqual(_question_artist({"track_meta": "  Artist A  - Song - Remix"}), "artist a")
        self.assertEqual(_question_artist({"track_meta": "No Separator"}), "")
        self.assertEqual(_question_artist({}), "")

    def test_avoid_adjacent_artists_separates_clusters_without_dropping(self):
        questions = [
            {"id": "1", "track_meta": "Кино - Песня 1"},
            {"id": "2", "track_meta": "Кино - Песня 2"},
            {"id": "3", "track_meta": "Кино - Песня 3"},
            {"id": "4", "track_meta": "Земфира - Песня 1"},
            {"id": "5", "track_meta": "Сплин - Песня 1"},
        ]
        ordered = avoid_adjacent_artists(questions)
        self.assertIsNot(ordered, questions)
        self.assertEqual(sorted(q["id"] for q in ordered), ["1", "2", "3", "4", "5"])
        artists = [_question_artist(q) for q in ordered]
        self.assertTrue(all(a != b for a, b in zip(artists, artists[1:])))

    def test_avoid_adjacent_artists_handles_unavoidable_and_empty_meta(self):
        unavoidable = [
            {"id": "1", "track_meta": "A - 1"},
            {"id": "2", "track_meta": "A - 2"},
            {"id": "3", "track_meta": "A - 3"},
        ]
        self.assertEqual(len(avoid_adjacent_artists(unavoidable)), 3)

        mixed_empty = [
            {"id": "1", "track_meta": ""},
            {"id": "2", "track_meta": ""},
            {"id": "3", "track_meta": "A - 1"},
            {"id": "4", "track_meta": "A - 2"},
        ]
        ordered = avoid_adjacent_artists(mixed_empty)
        self.assertEqual(sorted(q["id"] for q in ordered), ["1", "2", "3", "4"])
        artists = [_question_artist(q) for q in ordered]
        self.assertFalse(any(a and a == b for a, b in zip(artists, artists[1:])))

    def test_avoid_adjacent_artists_dominant_artist_over_half(self):
        dominant = [
            {"id": "1", "track_meta": "A - 1"},
            {"id": "2", "track_meta": "A - 2"},
            {"id": "3", "track_meta": "A - 3"},
            {"id": "4", "track_meta": "A - 4"},
            {"id": "5", "track_meta": "B - 1"},
        ]
        ordered = avoid_adjacent_artists(dominant)
        self.assertEqual(sorted(q["id"] for q in ordered), ["1", "2", "3", "4", "5"])
        artists = [_question_artist(q) for q in ordered]
        adjacent_repeats = sum(1 for a, b in zip(artists, artists[1:]) if a and a == b)
        # With 4x A and 1x B, mathematical minimum adjacent repeats is 2
        self.assertEqual(adjacent_repeats, 2)

    def test_mix_player_questions_avoids_adjacent_artists_when_possible(self):
        groups = [
            [
                {"id": "0-1", "track_meta": "Artist A - Song 1"},
                {"id": "0-2", "track_meta": "Artist B - Song 1"},
            ],
            [
                {"id": "1-1", "track_meta": "Artist A - Song 2"},
                {"id": "1-2", "track_meta": "Artist C - Song 1"},
            ],
        ]
        for seed in range(25):
            with self.subTest(seed=seed):
                result, repeats = mix_player_questions(groups, random.Random(seed))
                self.assertEqual(repeats, 0)
                self.assertEqual(len(result), 4)
                artists = [_question_artist(q) for q in result]
                self.assertTrue(all(a != b for a, b in zip(artists, artists[1:])))


class TrackOrderIntegrationTests(unittest.TestCase):
    """Настройка проходит путь от /start до generation_task в дочернем процессе."""

    def load_function(self, name, namespace):
        path = ROOT / "src" / "game" / "generator_service.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        node.decorator_list = []
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        return namespace[name]

    def call_start(self, data):
        queue = Mock()
        namespace = {
            "job_status_lock": threading.Lock(),
            "job_status": {"is_busy": False},
            "request": SimpleNamespace(json=data),
            "jsonify": lambda d: d,
            "is_valid_game_id": lambda v: True,
            "task_queue": queue,
            "player_blocks": player_blocks,
        }
        return self.load_function("start_gen", namespace)(), queue

    def test_invalid_blocks_are_rejected_before_queueing(self):
        result, queue = self.call_start({"game_id": "TEST", "urls": [track(1)], "player_count": 2})
        self.assertEqual(result[1], 400)
        queue.put.assert_not_called()

    def test_setting_survives_queue(self):
        result, queue = self.call_start(
            {"game_id": "TEST", "urls": [track(1), track(2)], "player_count": 2}
        )
        self.assertEqual(queue.put.call_args.args[0]["player_count"], 2)

    def test_setting_reaches_child_process(self):
        task = {"game_id": "TEST", "urls": [], "player_count": 3}
        target = Mock()
        namespace = {
            "_ForwardedStatus": lambda events: {},
            "generation_task": target,
            "_GIGAAM_STATE": {},
            "job_status": {},
            "log": Mock(),
        }
        self.load_function("_generation_child", namespace)(task, Mock(), 0)
        target.assert_called_once_with("TEST", None, [], 3)


if __name__ == "__main__":
    unittest.main()
