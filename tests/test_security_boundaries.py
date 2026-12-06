"""Security and round-control checks using real Flask/Socket.IO clients."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.game_app_logic_loader import load_game_app_logic
from tests.generator_service_logic_loader import load_generator_service_logic

ROOT = Path(__file__).resolve().parents[1]
HAS_WEB = all(importlib.util.find_spec(name) for name in ('flask', 'flask_socketio', 'requests'))


class IdentifierBoundaryTests(unittest.TestCase):
    def test_game_ids_reject_trailing_newlines_in_both_services(self):
        for loader in (load_game_app_logic, load_generator_service_logic):
            validate = loader()['is_valid_game_id']
            with self.subTest(loader=loader.__name__):
                self.assertFalse(validate('ABCD\n'))
                self.assertTrue(validate('ABCD-123'))


@unittest.skipUnless(HAS_WEB, 'Install tests/requirements.txt for web integration tests')
class WebSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        previous = os.getcwd()
        try:
            os.chdir(cls.temp.name)
            spec = importlib.util.spec_from_file_location('audit_game_app', ROOT / 'src/game/game_app.py')
            cls.module = importlib.util.module_from_spec(spec)
            with patch.dict(os.environ, {'ADMIN_PASSWORD': 'test-only-password'}):
                spec.loader.exec_module(cls.module)
        finally:
            os.chdir(previous)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.m = self.module
        self.m.game = self.m.GameState()
        self.m.admin_sids.clear()
        self.m._clear_game_state_file()
        self.clients = []

    def tearDown(self):
        for client in self.clients:
            if client.is_connected():
                client.disconnect()

    def client(self, admin=False):
        auth = {'admin': True, 'key': 'test-only-password'} if admin else None
        client = self.m.socketio.test_client(self.m.app, auth=auth)
        self.clients.append(client)
        return client

    def test_untrusted_origin_cannot_open_socket(self):
        response = self.m.app.test_client().get(
            '/socket.io/?EIO=4&transport=polling', headers={'Origin': 'https://untrusted.example'})
        self.assertEqual(response.status_code, 400)

    def test_same_origin_can_open_socket(self):
        response = self.m.app.test_client().get(
            '/socket.io/?EIO=4&transport=polling', headers={'Origin': 'http://localhost'})
        self.assertEqual(response.status_code, 200)

    def test_https_proxy_and_nondefault_port_can_open_socket(self):
        for host, origin, proto in (
            ('quiz.example:5002', 'http://quiz.example:5002', 'http'),
            ('quiz.example', 'https://quiz.example', 'https'),
        ):
            with self.subTest(origin=origin):
                response = self.m.app.test_client().get(
                    '/socket.io/?EIO=4&transport=polling',
                    headers={'Host': host, 'Origin': origin, 'X-Forwarded-Proto': proto})
                self.assertEqual(response.status_code, 200)

    def test_anonymous_client_cannot_create_game(self):
        client = self.client()
        client.emit('admin_create_game')
        self.assertIsNone(self.m.game.game_id)
        self.assertIn('admin_auth_required', [e['name'] for e in client.get_received()])

    def test_wrong_password_cannot_create_game(self):
        client = self.client()
        client.emit('join_admin', {'key': 'wrong'})
        client.emit('admin_create_game')
        self.assertIsNone(self.m.game.game_id)

    def test_authorized_admin_can_create_game(self):
        self.client(admin=True).emit('admin_create_game')
        self.assertIsNotNone(self.m.game.game_id)

    def test_player_does_not_receive_answer_before_reveal(self):
        self.m.game.game_id = 'TEST'
        self.m.game.questions = [{'id': 'q1', 'question': 'A ___', 'answer': 'hidden-answer'}]
        self.m.game.current_q_index = 0
        self.m.game.current_phase = 'question'
        self.m.game.is_active = True
        player = self.client()
        player.emit('join_game', {'name': 'Alice', 'player_id': 'alice-private-id'})
        events = player.get_received()
        self.assertIn('new_question', [e['name'] for e in events])
        self.assertNotIn('hidden-answer', str(events))
        self.assertNotIn('admin_update', [e['name'] for e in events])

    def test_other_browser_cannot_take_existing_player_name(self):
        self.m.game.game_id = 'TEST'
        owner = self.client()
        owner.emit('join_game', {'name': 'Alice', 'player_id': 'owner-id'})
        owner.disconnect()
        other = self.client()
        other.emit('join_game', {'name': 'Alice', 'player_id': 'other-id'})
        self.assertIn('join_error', [e['name'] for e in other.get_received()])
        self.assertEqual(len(self.m.game.players), 1)

    def test_round_scoring_reconnect_and_game_completion(self):
        import json
        admin = self.client(admin=True)
        admin.emit('admin_create_game')
        gid = self.m.game.game_id
        questions = [{'id': 'q1', 'question': 'White ___', 'answer': 'snow'}]
        Path(self.m.MEDIA_ROOT, f'{gid}-questions.json').write_text(json.dumps(questions))
        admin.emit('admin_start_round')
        alice, bob, waiting = self.client(), self.client(), self.client()
        for client, name in ((alice, 'Alice'), (bob, 'Bob'), (waiting, 'Charlie')):
            client.emit('join_game', {'name': name, 'player_id': name + '-private'})
        admin.emit('admin_next_question', {'from_index': -1})
        self.assertEqual(self.m.game.current_phase, 'question')
        alice.emit('submit_answer', {'answer': 'snow'})
        self.assertTrue(all(p['last_answer'] is None for p in self.m.game.players.values()))
        admin.emit('admin_audio_finished')
        alice.emit('submit_answer', {'answer': 'snow'})
        bob.emit('submit_answer', {'answer': 'rain'})
        alice.disconnect()
        alice = self.client()
        alice.emit('join_game', {'name': 'Alice', 'player_id': 'Alice-private'})
        restored = next(p for p in self.m.game.players.values() if p['name'] == 'Alice')
        self.assertEqual(restored['last_answer'], 'snow')
        admin.emit('admin_show_answer')
        scores = {p['name']: p['score'] for p in self.m.game.players.values()}
        self.assertEqual(scores, {'Alice': 2, 'Bob': 0, 'Charlie': 0})
        admin.emit('admin_show_answer')
        self.assertEqual(restored['score'], 2, 'Repeated reveal must not award points twice')
        admin.emit('admin_audio_finished')
        admin.emit('admin_next_question', {'from_index': 0})
        self.assertEqual(self.m.game.current_phase, 'finished')
        self.assertEqual(self.m.game.final_results['winners'], [{'name': 'Alice', 'score': 2}])

    def test_vip_cannot_skip_answer_audio_before_admin_finishes_it(self):
        self.m.game.game_id = 'TEST'
        player = self.client()
        player.emit('join_game', {'name': 'Alice', 'player_id': 'owner-id'})
        self.m.game.questions = [
            {'id': 'q1', 'question': 'A ___', 'answer': 'first'},
            {'id': 'q2', 'question': 'B ___', 'answer': 'second'},
        ]
        self.m.game.current_q_index = 0
        self.m.game.current_phase = 'answer'
        self.m.game.is_active = True
        self.m.game.next_allowed = False
        player.emit('player_next_question')
        self.assertEqual(self.m.game.current_q_index, 0)
        self.client(admin=True).emit('admin_audio_finished')
        player.emit('player_next_question')
        self.assertEqual(self.m.game.current_q_index, 1)

    def _round_with_two_players(self):
        """Первым вошёл Alice, вторым Bob; раунд дошёл до показа ответа."""
        self.m.game.game_id = 'TEST'
        self.m.game.questions = [
            {'id': 'q1', 'question': 'A ___', 'answer': 'first'},
            {'id': 'q2', 'question': 'B ___', 'answer': 'second'},
        ]
        self.m.game.is_active = True
        admin = self.client(admin=True)
        alice, bob = self.client(), self.client()
        alice.emit('join_game', {'name': 'Alice', 'player_id': 'alice-id'})
        bob.emit('join_game', {'name': 'Bob', 'player_id': 'bob-id'})
        admin.emit('admin_next_question', {'from_index': -1})
        admin.emit('admin_audio_finished')
        alice.emit('submit_answer', {'answer': 'first'})
        admin.emit('admin_show_answer')
        return admin, alice, bob

    def _sid(self, client):
        return self.m.socketio.server.manager.sid_from_eio_sid(client.eio_sid, '/')

    def _vip_name(self):
        return self.m.game.players[self.m.pick_vip_sid(self.m.game.players)]['name']

    def test_first_player_keeps_next_button_after_reconnect(self):
        admin, alice, bob = self._round_with_two_players()
        self.assertEqual(self._vip_name(), 'Alice')
        # Уснул телефон: соединение оборвалось, игрок вернулся с новым sid.
        alice.disconnect()
        self.assertEqual(self._vip_name(), 'Bob', 'пока Alice нет, листает Bob')
        alice = self.client()
        alice.emit('join_game', {'name': 'Alice', 'player_id': 'alice-id'})
        self.assertEqual(self._vip_name(), 'Alice', 'вернувшийся первый игрок снова VIP')
        alice.get_received(); bob.get_received()
        admin.emit('admin_audio_finished')
        vip_ids = [e['args'][0]['vip_id'] for e in alice.get_received()
                   if e['name'] == 'allow_next_question']
        self.assertEqual(vip_ids, [self._sid(alice)])
        bob.emit('player_next_question')
        self.assertEqual(self.m.game.current_q_index, 0, 'чужое «Далее» не листает')
        alice.emit('player_next_question')
        self.assertEqual(self.m.game.current_q_index, 1)

    def test_player_back_during_answer_sees_answer_and_next_button(self):
        admin, alice, bob = self._round_with_two_players()
        admin.emit('admin_audio_finished')          # «Далее» уже разрешено
        alice.disconnect()
        alice = self.client()
        alice.emit('join_game', {'name': 'Alice', 'player_id': 'alice-id'})
        events = alice.get_received()
        names = [e['name'] for e in events]
        self.assertIn('show_answer_client', names)
        self.assertNotIn('new_question', names, 'не экран вопроса во время показа ответа')
        shown = next(e['args'][0] for e in events if e['name'] == 'show_answer_client')
        self.assertEqual((shown['answer'], shown['my_delta']), ('first', 2))
        allow = [e['args'][0]['vip_id'] for e in events if e['name'] == 'allow_next_question']
        self.assertEqual(allow, [self._sid(alice)])
        # Bob, который держал кнопку, пока Alice не было, получает сигнал её убрать.
        self.assertIn(self._sid(alice), [e['args'][0]['vip_id'] for e in bob.get_received()
                                         if e['name'] == 'allow_next_question'])

    def test_track_meta_not_leaked_during_question_phase_but_shown_on_reveal(self):
        self.m.game.game_id = 'META'
        self.m.game.questions = [{
            'id': 'q1',
            'question': 'Sing it ___',
            'answer': 'loudly',
            'track_meta': 'Secret Artist - Secret Title',
            'is_asr_track': True,
        }]
        self.m.game.is_active = True
        admin = self.client(admin=True)
        alice = self.client()
        alice.emit('join_game', {'name': 'Alice', 'player_id': 'alice-id'})
        alice.get_received()

        admin.emit('admin_next_question', {'from_index': -1})
        q_events = alice.get_received()
        new_q = next(e['args'][0] for e in q_events if e['name'] == 'new_question')
        self.assertNotIn('track_meta', new_q)
        self.assertTrue(new_q['is_asr_track'])
        self.assertNotIn('Secret Artist', str(q_events))

        # Reconnect during question phase must also hide track_meta
        alice.disconnect()
        alice = self.client()
        alice.emit('join_game', {'name': 'Alice', 'player_id': 'alice-id'})
        rejoin_events = alice.get_received()
        self.assertNotIn('Secret Artist', str(rejoin_events))
        status = next(e['args'][0] for e in rejoin_events if e['name'] == 'game_status')
        self.assertNotIn('track_meta', status['question_data'])
        self.assertTrue(status['question_data']['is_asr_track'])

        # Reveal must include track_meta
        admin.emit('admin_show_answer')
        reveal_events = alice.get_received()
        shown = next(e['args'][0] for e in reveal_events if e['name'] == 'show_answer_client')
        self.assertEqual(shown['track_meta'], 'Secret Artist - Secret Title')

    def test_typo_tolerant_scoring_and_admin_accept_answer_with_live_sync(self):
        self.m.game.game_id = 'TYPO'
        self.m.game.questions = [{
            'id': 'q1',
            'question': 'Say ___',
            'answer': 'привет',
            'track_meta': 'Artist - Song',
        }]
        self.m.game.is_active = True
        admin = self.client(admin=True)
        alice, bob = self.client(), self.client()
        alice.emit('join_game', {'name': 'Alice', 'player_id': 'a-id'})
        bob.emit('join_game', {'name': 'Bob', 'player_id': 'b-id'})
        admin.emit('admin_next_question', {'from_index': -1})
        admin.emit('admin_audio_finished')
        with patch.object(self.m.socketio, 'start_background_task'):
            # Alice has a single adjacent transposition typo -> auto-accepted
            alice.emit('submit_answer', {'answer': 'првиет'})
            # Bob has a wrong answer -> 0 pts initially
            bob.emit('submit_answer', {'answer': 'покачто'})
        admin.get_received(); alice.get_received(); bob.get_received()

        admin.emit('admin_show_answer')
        scores = {p['name']: p['score'] for p in self.m.game.players.values()}
        self.assertEqual(scores, {'Alice': 2, 'Bob': 0})

        # Anonymous cannot accept answer
        bob.emit('admin_accept_answer', {'name': 'Bob'})
        self.assertEqual(self.m.game.players[self._sid(bob)]['score'], 0)

        # Admin accepts Bob's answer (+2 once, live leaderboard_update & updated round_results)
        admin.get_received(); bob.get_received()
        admin.emit('admin_accept_answer', {'name': 'bob'})
        self.assertEqual(self.m.game.players[self._sid(bob)]['score'], 2)
        self.assertEqual(self.m.game.last_reveal['deltas']['Bob'], 2)

        bob_events = bob.get_received()
        lb_evt = next(e['args'][0] for e in bob_events if e['name'] == 'leaderboard_update')
        self.assertEqual(lb_evt['accepted_name'], 'Bob')
        self.assertEqual({p['name']: p['score'] for p in lb_evt['leaderboard']}, {'Alice': 2, 'Bob': 2})

        admin_events = admin.get_received()
        round_res = next(e['args'][0] for e in admin_events if e['name'] == 'round_results')
        bob_row = next(r for r in round_res if r['name'] == 'Bob')
        self.assertTrue(bob_row['is_correct'])

        # Duplicate accept does not award another +2
        admin.emit('admin_accept_answer', {'name': 'Bob'})
        self.assertEqual(self.m.game.players[self._sid(bob)]['score'], 2)

        # Manual give/take point also emits leaderboard_update to players
        bob.get_received()
        admin.emit('admin_give_point', {'id': self._sid(bob)})
        self.assertEqual(self.m.game.players[self._sid(bob)]['score'], 3)
        self.assertIn('leaderboard_update', [e['name'] for e in bob.get_received()])

        bob.get_received()
        admin.emit('admin_take_point', {'id': self._sid(bob)})
        self.assertEqual(self.m.game.players[self._sid(bob)]['score'], 2)
        self.assertIn('leaderboard_update', [e['name'] for e in bob.get_received()])

    def test_scan_saved_games_requires_both_nonempty_audio_files(self):
        import json
        gid_ok = 'GOOD1'
        gid_missing2 = 'MISS2'
        gid_empty = 'ZERO2'
        qs = [{'id': 'q1', 'question': 'A ___', 'answer': 'test'}]
        for gid in (gid_ok, gid_missing2, gid_empty):
            Path(self.m.MEDIA_ROOT, f'{gid}-questions.json').write_text(json.dumps(qs))
            mdir = Path(self.m.MEDIA_ROOT, f'{gid}-media')
            mdir.mkdir(exist_ok=True)
            (mdir / 'q1-1.mp3').write_bytes(b'audio1')
        (Path(self.m.MEDIA_ROOT, f'{gid_ok}-media') / 'q1-2.mp3').write_bytes(b'audio2')
        (Path(self.m.MEDIA_ROOT, f'{gid_empty}-media') / 'q1-2.mp3').write_bytes(b'')

        scanned = {g['game_id']: g for g in self.m.scan_saved_games()}
        self.assertTrue(scanned[gid_ok]['is_valid'])
        self.assertFalse(scanned[gid_missing2]['is_valid'])
        self.assertFalse(scanned[gid_empty]['is_valid'])

    def test_active_game_state_persists_and_restores_across_restart(self):
        import json
        admin = self.client(admin=True)
        admin.emit('admin_create_game')
        gid = self.m.game.game_id
        qs = [{'id': 'q1', 'question': 'White ___', 'answer': 'snow'}]
        Path(self.m.MEDIA_ROOT, f'{gid}-questions.json').write_text(json.dumps(qs))
        admin.emit('admin_start_round')
        alice = self.client()
        alice.emit('join_game', {'name': 'Alice', 'player_id': 'alice-secret'})
        admin.emit('admin_next_question', {'from_index': -1})
        admin.emit('admin_audio_finished')
        with patch.object(self.m.socketio, 'start_background_task'):
            alice.emit('submit_answer', {'answer': 'snow'})
        admin.emit('admin_show_answer')

        state_file = Path(self.m._state_file_path())
        self.assertTrue(state_file.exists())

        # Simulate server restart
        alice.disconnect()
        self.m.game = self.m.GameState()
        self.assertTrue(self.m._load_game_state_on_startup())
        self.assertEqual(self.m.game.game_id, gid)
        self.assertEqual(self.m.game.current_phase, 'answer')
        self.assertEqual(len(self.m.game.players), 1)
        restored_sid, restored_p = next(iter(self.m.game.players.items()))
        self.assertTrue(restored_sid.startswith('offline:'))
        self.assertFalse(restored_p['online'])
        self.assertEqual(restored_p['score'], 2)

        # Stranger with wrong player_id cannot steal restored Alice
        impostor = self.client()
        impostor.emit('join_game', {'name': 'Alice', 'player_id': 'wrong-id'})
        self.assertIn('join_error', [e['name'] for e in impostor.get_received()])

        # Real Alice reclaims her score and receives answer state
        alice2 = self.client()
        alice2.emit('join_game', {'name': 'Alice', 'player_id': 'alice-secret'})
        events = alice2.get_received()
        self.assertIn('show_answer_client', [e['name'] for e in events])
        reclaimed = self.m.game.players[self._sid(alice2)]
        self.assertTrue(reclaimed['online'])
        self.assertEqual(reclaimed['score'], 2)

        # Hard reset clears state file
        admin.emit('admin_hard_reset')
        self.assertFalse(state_file.exists())

    def test_reconnect_on_finished_phase_receives_final_results(self):
        self.m.game.game_id = 'DONE'
        self.m.game.questions = [{'id': 'q1', 'question': 'A ___', 'answer': 'snow'}]
        self.m.game.is_active = True
        admin = self.client(admin=True)
        alice = self.client()
        alice.emit('join_game', {'name': 'Alice', 'player_id': 'alice-id'})
        admin.emit('admin_end_game')
        alice.disconnect()

        alice2 = self.client()
        alice2.emit('join_game', {'name': 'Alice', 'player_id': 'alice-id'})
        events = alice2.get_received()
        status = next(e['args'][0] for e in events if e['name'] == 'game_status')
        self.assertEqual(status['state'], 'finished')
        self.assertEqual(status['final_results']['winners'], [{'name': 'Alice', 'score': 0}])
