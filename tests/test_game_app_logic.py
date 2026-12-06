import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.game_app_logic_loader import load_game_app_logic


logic = load_game_app_logic()
MIN_PLAYER_ANSWER_LENGTH = logic["MIN_PLAYER_ANSWER_LENGTH"]
validate_player_answer_text = logic["validate_player_answer_text"]
normalize_answer_strict = logic["normalize_answer_strict"]
_damerau_levenshtein = logic["_damerau_levenshtein"]
is_answer_match = logic["is_answer_match"]
_is_asr_question = logic["_is_asr_question"]
HAS_FLASK_DEPS = all(importlib.util.find_spec(name) for name in ("flask", "requests"))


class GameAppLogicTests(unittest.TestCase):
    def test_rejects_answers_shorter_than_minimum_after_normalization(self):
        is_valid, message = validate_player_answer_text(" а-б ")

        self.assertFalse(is_valid)
        self.assertIn(str(MIN_PLAYER_ANSWER_LENGTH), message)

    def test_accepts_answers_with_four_or_more_meaningful_characters(self):
        is_valid, message = validate_player_answer_text("снег")

        self.assertTrue(is_valid)
        self.assertEqual(message, "")

    def test_rejects_punctuation_only_input(self):
        is_valid, message = validate_player_answer_text("...")

        self.assertFalse(is_valid)
        self.assertIn(str(MIN_PLAYER_ANSWER_LENGTH), message)


class GameStateHelpersTests(unittest.TestCase):
    def test_game_id_is_restricted_to_safe_characters(self):
        is_valid_game_id = logic["is_valid_game_id"]
        self.assertTrue(is_valid_game_id("ABCD"))
        self.assertFalse(is_valid_game_id("../x"))
        self.assertFalse(is_valid_game_id(""))
        self.assertFalse(is_valid_game_id(None))
        self.assertFalse(is_valid_game_id("A" * 33))

    def test_vip_is_first_player_on_line(self):
        players = {"s1": {"online": False}, "s2": {"online": True}, "s3": {}}
        self.assertEqual(logic["pick_vip_sid"](players), "s2")
        self.assertIsNone(logic["pick_vip_sid"]({"s1": {"online": False}}))

    def test_only_online_players_are_awaited(self):
        players = {"s1": {"online": False, "last_answer": None},
                   "s2": {"online": True, "last_answer": "снег"}}
        waiting = logic["online_players"](players)
        self.assertEqual(list(waiting), ["s2"])
        self.assertTrue(all(p["last_answer"] for p in waiting.values()))


class AnswerMatchingTests(unittest.TestCase):
    def test_normalize_answer_strict_strips_underscores_and_yo(self):
        self.assertEqual(normalize_answer_strict("Ёлка_2025!"), "елка2025")
        self.assertEqual(normalize_answer_strict("___"), "")

    def test_damerau_levenshtein_operations(self):
        self.assertEqual(_damerau_levenshtein("привет", "привет"), 0)
        self.assertEqual(_damerau_levenshtein("привет", "првиет"), 1)  # transposition
        self.assertEqual(_damerau_levenshtein("привет", "привт"), 1)   # deletion
        self.assertEqual(_damerau_levenshtein("привет", "привеет"), 1) # insertion
        self.assertEqual(_damerau_levenshtein("привет", "приват"), 1)  # substitution
        self.assertEqual(_damerau_levenshtein("привет", "пока"), 5)
        self.assertEqual(_damerau_levenshtein("", "abc"), 3)

    def test_is_answer_match_exact_and_single_typo_rules(self):
        self.assertTrue(is_answer_match("Ёжик!", "ежик"))
        self.assertTrue(is_answer_match("првиет", "привет"))
        self.assertTrue(is_answer_match("привт", "привет"))
        self.assertTrue(is_answer_match("привеет", "привет"))
        self.assertTrue(is_answer_match("приват", "привет"))
        # Different first or last char is rejected even if distance == 1
        self.assertFalse(is_answer_match("бривет", "привет"))
        self.assertFalse(is_answer_match("приветы", "привет"))
        # Short answers require exact match (len(c) < 6)
        self.assertFalse(is_answer_match("ветир", "ветер"))
        self.assertFalse(is_answer_match("сниг", "снег"))
        # Distance >= 2 is rejected
        self.assertFalse(is_answer_match("прават", "привет"))
        # Empty input is never a match
        self.assertFalse(is_answer_match("", "привет"))
        self.assertFalse(is_answer_match("___", "___"))

    def test_is_asr_question_flag_and_backward_compat(self):
        self.assertTrue(_is_asr_question({"is_asr_track": True, "track_meta": ""}))
        self.assertFalse(_is_asr_question({"is_asr_track": False, "track_meta": "Artist - Song"}))
        # Backward compatibility for older saved packs without is_asr_track
        self.assertTrue(_is_asr_question({"track_meta": "Artist - Song"}))
        self.assertFalse(_is_asr_question({"track_meta": ""}))
        self.assertFalse(_is_asr_question({}))


@unittest.skipUnless(HAS_FLASK_DEPS, "Install flask and requests for game_app runtime behavior tests")
class GameAppRuntimeBehaviorTests(unittest.TestCase):
    """Tests game_app handlers & disk persistence with an in-memory SocketIO stub."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.emitted = []
        emitted = self.emitted

        class FakeSocketIO:
            def __init__(self, app, **kw):
                self.handlers = {}

            def on(self, event):
                def dec(fn):
                    self.handlers[event] = fn
                    return fn
                return dec

            def emit(self, event, data=None, to=None):
                emitted.append((event, data, to))

            def start_background_task(self, fn, *a, **kw):
                pass

            def sleep(self, s):
                pass

        fake_sio = types.ModuleType("flask_socketio")
        fake_sio.SocketIO = FakeSocketIO
        fake_sio.emit = lambda event, data=None, to=None: emitted.append((event, data, to))
        fake_sio.join_room = lambda room: None

        root = Path(__file__).resolve().parents[1]
        prev = os.getcwd()
        os.chdir(self.temp.name)
        try:
            with patch.dict(sys.modules, {"flask_socketio": fake_sio}), \
                 patch.dict(os.environ, {"ADMIN_PASSWORD": "secret"}):
                spec = importlib.util.spec_from_file_location("ga_stub_test", root / "src/game/game_app.py")
                self.m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(self.m)
        finally:
            os.chdir(prev)

        self.m.admin_sids.add("admin1")

    def tearDown(self):
        self.temp.cleanup()

    def test_no_track_meta_spoiler_and_reveal_metadata(self):
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_create()
        gid = self.m.game.game_id
        qs = [{
            "id": "q1",
            "question": "Sing ___",
            "answer": "привет",
            "track_meta": "Secret Band - Secret Song",
            "is_asr_track": True,
        }]
        Path(self.m.MEDIA_ROOT, f"{gid}-questions.json").write_text(json.dumps(qs), encoding="utf-8")
        self.m.admin_start_round()

        self.m.request = types.SimpleNamespace(sid="p1")
        self.m.on_join({"name": "Alice", "player_id": "a1"})

        self.emitted.clear()
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_next({"from_index": -1})
        nq = next(d for ev, d, _ in self.emitted if ev == "new_question")
        self.assertNotIn("track_meta", nq)
        self.assertTrue(nq["is_asr_track"])
        self.assertNotIn("Secret Band", str(self.emitted))

        state = self.m._get_client_state()
        self.assertNotIn("track_meta", state["question_data"])
        self.assertTrue(state["question_data"]["is_asr_track"])

        # Reconnect during question still hides track_meta
        self.emitted.clear()
        self.m.request = types.SimpleNamespace(sid="p1b")
        self.m.on_join({"name": "Alice", "player_id": "a1"})
        self.assertNotIn("Secret Band", str(self.emitted))

        # Reveal shows track_meta
        self.emitted.clear()
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_show()
        shown = next(d for ev, d, _ in self.emitted if ev == "show_answer_client")
        self.assertEqual(shown["track_meta"], "Secret Band - Secret Song")

    def test_typo_scoring_admin_accept_and_live_leaderboard_sync(self):
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_create()
        gid = self.m.game.game_id
        qs = [{"id": "q1", "question": "Say ___", "answer": "привет", "track_meta": "A - B"}]
        Path(self.m.MEDIA_ROOT, f"{gid}-questions.json").write_text(json.dumps(qs), encoding="utf-8")
        self.m.admin_start_round()

        self.m.request = types.SimpleNamespace(sid="p1")
        self.m.on_join({"name": "Alice", "player_id": "a1"})
        self.m.request = types.SimpleNamespace(sid="p2")
        self.m.on_join({"name": "Bob", "player_id": "b1"})

        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_next({"from_index": -1})
        self.m.admin_audio_finished()

        self.m.request = types.SimpleNamespace(sid="p1")
        self.m.on_answer({"answer": "првиет"})
        self.m.request = types.SimpleNamespace(sid="p2")
        self.m.on_answer({"answer": "неверно"})

        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_show()
        self.assertEqual(self.m.game.players["p1"]["score"], 2)
        self.assertEqual(self.m.game.players["p2"]["score"], 0)

        # Admin accepts Bob's answer
        self.emitted.clear()
        self.m.admin_accept_answer({"name": "bob"})
        self.assertEqual(self.m.game.players["p2"]["score"], 2)
        self.assertEqual(self.m.game.last_reveal["deltas"]["Bob"], 2)
        lb = next(d for ev, d, to in self.emitted if ev == "leaderboard_update" and to == "players")
        self.assertEqual(lb["accepted_name"], "Bob")
        rr = next(d for ev, d, to in self.emitted if ev == "round_results" and to == "admin_room")
        self.assertTrue(next(r for r in rr if r["name"] == "Bob")["is_correct"])

        # Duplicate accept does not award twice
        self.m.admin_accept_answer({"name": "Bob"})
        self.assertEqual(self.m.game.players["p2"]["score"], 2)

        # Manual give/take emit leaderboard_update
        self.emitted.clear()
        self.m.admin_give({"id": "p2"})
        self.assertEqual(self.m.game.players["p2"]["score"], 3)
        self.assertTrue(any(ev == "leaderboard_update" for ev, _, _ in self.emitted))

        self.emitted.clear()
        self.m.admin_take({"id": "p2"})
        self.assertEqual(self.m.game.players["p2"]["score"], 2)
        self.assertTrue(any(ev == "leaderboard_update" for ev, _, _ in self.emitted))

    def test_scan_saved_games_and_disk_state_persistence(self):
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_create()
        gid = self.m.game.game_id
        qs = [{"id": "q1", "question": "A ___", "answer": "snow"}]
        Path(self.m.MEDIA_ROOT, f"{gid}-questions.json").write_text(json.dumps(qs), encoding="utf-8")
        mdir = Path(self.m.MEDIA_ROOT, f"{gid}-media")
        mdir.mkdir()
        (mdir / "q1-1.mp3").write_bytes(b"clip1")
        self.assertFalse(self.m.scan_saved_games()[0]["is_valid"])
        (mdir / "q1-2.mp3").write_bytes(b"")
        self.assertFalse(self.m.scan_saved_games()[0]["is_valid"])
        (mdir / "q1-2.mp3").write_bytes(b"clip2")
        self.assertTrue(self.m.scan_saved_games()[0]["is_valid"])

        self.m.admin_start_round()
        self.m.request = types.SimpleNamespace(sid="p1")
        self.m.on_join({"name": "Alice", "player_id": "aid"})
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_next({"from_index": -1})
        self.m.admin_audio_finished()
        self.m.request = types.SimpleNamespace(sid="p1")
        self.m.on_answer({"answer": "snow"})
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_show()

        state_file = Path(self.m._state_file_path())
        self.assertTrue(state_file.exists())

        # Restore across restart
        self.m.game = self.m.GameState()
        self.assertTrue(self.m._load_game_state_on_startup())
        self.assertEqual(self.m.game.game_id, gid)
        self.assertEqual(self.m.game.current_phase, "answer")
        sid, p = next(iter(self.m.game.players.items()))
        self.assertTrue(sid.startswith("offline:"))
        self.assertFalse(p["online"])
        self.assertEqual(p["score"], 2)

        # Reclaim via player_id
        self.m.request = types.SimpleNamespace(sid="live1")
        self.m.on_join({"name": "Alice", "player_id": "aid"})
        self.assertIn("live1", self.m.game.players)
        self.assertTrue(self.m.game.players["live1"]["online"])
        self.assertEqual(self.m.game.players["live1"]["score"], 2)

        # Hard reset clears state file
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_hard_reset()
        self.assertFalse(state_file.exists())

    def test_case_changed_reconnect_preserves_canonical_name_and_blocks_double_accept(self):
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_create()
        gid = self.m.game.game_id
        qs = [{"id": "q1", "question": "Say ___", "answer": "привет", "track_meta": "A - B"}]
        Path(self.m.MEDIA_ROOT, f"{gid}-questions.json").write_text(json.dumps(qs), encoding="utf-8")
        self.m.admin_start_round()

        self.m.request = types.SimpleNamespace(sid="p1")
        self.m.on_join({"name": "Alice", "player_id": "a1"})
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_next({"from_index": -1})
        self.m.admin_audio_finished()

        self.m.request = types.SimpleNamespace(sid="p1")
        self.m.on_answer({"answer": "привет"})
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_show()
        self.assertEqual(self.m.game.players["p1"]["score"], 2)

        # Reconnect with different casing ("alice")
        self.emitted.clear()
        self.m.request = types.SimpleNamespace(sid="p1_re")
        self.m.on_join({"name": "alice", "player_id": "a1"})

        self.assertEqual(self.m.game.players["p1_re"]["name"], "Alice")
        join_ok = next(d for ev, d, _ in self.emitted if ev == "join_success")
        self.assertEqual(join_ok["name"], "Alice")
        shown = next(d for ev, d, _ in self.emitted if ev == "show_answer_client")
        self.assertEqual(shown["my_delta"], 2)

        # admin_accept_answer must not award a second +2
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_accept_answer({"name": "alice"})
        self.assertEqual(self.m.game.players["p1_re"]["score"], 2)

    def test_malformed_state_file_does_not_crash_startup_load(self):
        state_file = Path(self.m._state_file_path())
        state_file.write_text('{"current_q_index": null}', encoding="utf-8")
        self.assertFalse(self.m._load_game_state_on_startup())

        state_file.write_text('{"players": {"s1": {"name": "Alice", "score": "bad"}}}', encoding="utf-8")
        self.assertFalse(self.m._load_game_state_on_startup())

    def test_admin_accept_answer_ignores_unanswered_player(self):
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_create()
        gid = self.m.game.game_id
        qs = [{"id": "q1", "question": "Say ___", "answer": "привет"}]
        Path(self.m.MEDIA_ROOT, f"{gid}-questions.json").write_text(json.dumps(qs), encoding="utf-8")
        self.m.admin_start_round()

        self.m.request = types.SimpleNamespace(sid="p1")
        self.m.on_join({"name": "Silent", "player_id": "s1"})
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_next({"from_index": -1})
        self.m.admin_audio_finished()
        self.m.admin_show()

        self.assertIsNone(self.m.game.players["p1"]["last_answer"])
        self.m.admin_accept_answer({"name": "Silent"})
        self.assertEqual(self.m.game.players["p1"]["score"], 0)
        self.assertEqual(self.m.game.last_reveal["deltas"]["Silent"], 0)

    def test_auto_show_ignores_stale_round_token_even_when_q_index_matches(self):
        self.m.request = types.SimpleNamespace(sid="admin1")
        self.m.admin_create()
        gid = self.m.game.game_id
        qs = [{"id": "q1", "question": "Say ___", "answer": "привет"}]
        Path(self.m.MEDIA_ROOT, f"{gid}-questions.json").write_text(json.dumps(qs), encoding="utf-8")
        self.m.admin_start_round()
        self.m.admin_next({"from_index": -1})

        old_token = self.m.game.round_token
        # Restart round -> current_q_index becomes 0 again, but round_token advances
        self.m.admin_start_round()
        self.m.admin_next({"from_index": -1})
        self.assertEqual(self.m.game.current_q_index, 0)
        self.assertNotEqual(self.m.game.round_token, old_token)

        self.m._auto_show(0, old_token)
        self.assertEqual(self.m.game.current_phase, "question")

        self.m._auto_show(0, self.m.game.round_token)
        self.assertEqual(self.m.game.current_phase, "answer")

    def test_save_game_state_uses_json_temp_file_and_cleans_up_on_error(self):
        self.m.game.game_id = "BAD"
        self.m.game.last_reveal = {"bad": object()}  # non-serializable
        self.m._save_game_state_locked()
        self.assertFalse(Path(self.m.MEDIA_ROOT, "_active_game_state.tmp.json").exists())
        self.assertFalse(Path(self.m.MEDIA_ROOT, "_active_game_state.json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
