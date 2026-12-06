import unittest

from tests.generator_service_logic_loader import load_generator_service_logic


logic = load_generator_service_logic()
QUESTION_WORD_GUARD_MS = logic["QUESTION_WORD_GUARD_MS"]
SHORT_TRACK_MIN_QUESTION_DURATION_MS = logic["SHORT_TRACK_MIN_QUESTION_DURATION_MS"]
build_context_string = logic["build_context_string"]
calculate_timings = logic["calculate_timings"]
question_window_has_enough_context = logic["question_window_has_enough_context"]
recover_segment_skipped_tokens = logic["recover_segment_skipped_tokens"]
get_algorithmic_choice = logic["get_algorithmic_choice"]
select_word_from_lyrics_algorithmically = logic["select_word_from_lyrics_algorithmically"]
rank_lyrics_candidates = logic["rank_lyrics_candidates"]
score_lyrics_rhyme_candidates = logic["score_lyrics_rhyme_candidates"]
extract_rhyme_words_from_lyrics = logic["extract_rhyme_words_from_lyrics"]
_clean_lyrics_line_text = logic["_clean_lyrics_line_text"]
parse_lrc_timed_lines = logic["parse_lrc_timed_lines"]
clean_lrc_lyrics = logic["clean_lrc_lyrics"]
align_words_with_lrc_timings = logic["align_words_with_lrc_timings"]
extract_title_stems = logic["extract_title_stems"]
is_title_word = logic["is_title_word"]
check_spoiler_in_question = logic["check_spoiler_in_question"]
should_keep_word_token = logic["should_keep_word_token"]
is_separator_fragment_candidate = logic["is_separator_fragment_candidate"]
build_question_payload = logic["build_question_payload"]
context_has_answer_spoiler = logic["context_has_answer_spoiler"]
_is_repetitive_vocalization = logic["_is_repetitive_vocalization"]


def make_word(
    word,
    start,
    end,
    *,
    is_eol=False,
    lyrics_line_idx=None,
    lyrics_line="",
    confidence=0.9,
    skipped_before=None,
    segment_text="",
):
    payload = {
        "word": word,
        "start": start,
        "end": end,
        "is_eol": is_eol,
        "confidence": confidence,
    }
    if lyrics_line_idx is not None:
        payload["lyrics_line_idx"] = lyrics_line_idx
    if lyrics_line:
        payload["lyrics_line"] = lyrics_line
    if skipped_before:
        payload["skipped_before"] = skipped_before
    if segment_text:
        payload["segment_text"] = segment_text
    return payload


class QuestionLogicTests(unittest.TestCase):
    def test_keeps_common_single_letter_russian_words(self):
        for word in ("и", "в", "к", "с", "я", "а", "о", "у"):
            with self.subTest(word=word):
                self.assertTrue(should_keep_word_token(word, confidence=0.35))

    def test_rejects_unknown_single_letter_noise(self):
        for word in ("z", "q", "1", "-", ""):
            with self.subTest(word=word):
                self.assertFalse(should_keep_word_token(word, confidence=0.95))

    def test_calculate_timings_uses_150ms_guard_before_answer_word(self):
        words = [
            make_word("медленно", 10.00, 10.60),
            make_word("гаснет", 35.00, 35.50, is_eol=True),
        ]

        question_times, answer_times = calculate_timings(words, 1)

        self.assertEqual(QUESTION_WORD_GUARD_MS, 150)
        self.assertEqual(question_times[1], 35000 - QUESTION_WORD_GUARD_MS)
        self.assertLess(question_times[1], int(words[1]["start"] * 1000))
        self.assertEqual(answer_times[0], 30000)

    def test_algorithmic_choice_is_deterministic_and_avoids_repeated_word(self):
        words = [
            make_word("вступление", 5.0, 5.7),
            make_word("белый", 13.0, 13.4),
            make_word("снег", 13.5, 14.0, is_eol=True),
            make_word("белый", 18.0, 18.4),
            make_word("снег", 18.5, 19.0, is_eol=True),
            make_word("неизбежность", 24.0, 24.8, is_eol=True),
            make_word("тает", 30.0, 30.4),
            make_word("город", 30.5, 31.1, is_eol=True),
        ]

        self.assertEqual(get_algorithmic_choice(words), 5)
        self.assertEqual(get_algorithmic_choice(words), 5)

    def test_lyrics_selection_prefers_occurrence_with_matching_line_mapping(self):
        official_lyrics = "\n".join(
            [
                "Город засыпает во тьме",
                "Остается свет в окне",
                "И внезапно слышу я",
                "Как приходит тишина",
                "Чтобы снова встретить рассвет",
                "И оставить в небе след",
            ]
        )
        # Одно и то же слово-рифма дважды: один раз на своей строке, второй —
        # ошибочно привязанное к чужой. Слова идут плотно: _score_occurrence
        # отбрасывает слово после паузы > 5 с, и в прежнем варианте теста
        # паузы по 11 с проверяли уже это правило, а не привязку к строке.
        words = [
            make_word("тьме", 13.0, 13.4, is_eol=True, lyrics_line_idx=0, lyrics_line="Город засыпает во тьме"),
            make_word("след", 16.0, 16.5, is_eol=True, lyrics_line_idx=5, lyrics_line="И оставить в небе след"),
            make_word("след", 19.0, 19.5, is_eol=True, lyrics_line_idx=1, lyrics_line="Остается свет в окне"),
        ]

        target_idx, answer_line, answer_line_idx = select_word_from_lyrics_algorithmically(official_lyrics, words)

        self.assertEqual(target_idx, 1)
        self.assertEqual(answer_line, "И оставить в небе след")
        self.assertEqual(answer_line_idx, 5)

    def test_build_context_string_uses_skipped_words_across_whole_context(self):
        words = [
            make_word("Замедляю", 98.00, 98.40),
            make_word("и", 98.45, 98.55),
            make_word("растягиваю", 98.60, 99.20),
            make_word("вечер", 99.25, 99.70),
            make_word("пою", 100.00, 100.30, skipped_before=["ведь", "я"]),
            make_word("только", 100.35, 100.70),
            make_word("редкие", 100.75, 101.20, skipped_before=["в"]),
            make_word("минуты", 101.30, 101.75),
        ]

        context = build_context_string(words, 7)

        self.assertEqual(
            context,
            "Замедляю и растягиваю вечер ведь я пою только в редкие ___",
        )

    def test_recover_segment_skipped_tokens_restores_short_preposition(self):
        segment_words = [
            make_word("Неужели", 88.80, 90.02),
            make_word("так", 90.08, 90.30),
            make_word("трудно", 90.36, 91.66),
            make_word("театр", 91.74, 92.26),
            make_word("успевать", 92.38, 93.98),
        ]

        restored = recover_segment_skipped_tokens(
            "Неужели так трудно в театр успевать",
            segment_words,
        )

        self.assertEqual(restored[3].get("skipped_before"), ["в"])

    def test_recover_segment_skipped_tokens_restores_short_meaningful_word(self):
        segment_words = [
            make_word("пустые", 91.02, 91.66),
            make_word("споры", 91.72, 92.44),
            make_word("год", 92.64, 92.88),
            make_word("ожидании", 92.98, 93.80),
        ]

        restored = recover_segment_skipped_tokens(
            "пустые споры весь год в ожидании",
            segment_words,
        )

        self.assertEqual(restored[2].get("skipped_before"), ["весь"])

    def test_build_context_string_deduplicates_overlapping_skipped_sequence(self):
        words = [
            make_word("Жди", 166.00, 166.20),
            make_word("пару", 166.22, 166.45),
            make_word("секунд", 166.47, 166.67),
            make_word("жди", 166.69, 166.88),
            make_word("нас", 166.90, 167.05),
            make_word("просто", 167.07, 167.27),
            make_word("жди", 167.29, 167.45),
            make_word("Пару", 167.47, 167.67, skipped_before=["Жди", "нас", "просто", "жди"]),
            make_word("секунд", 167.69, 167.97),
            make_word("до", 168.01, 168.21),
            make_word("рассвета", 168.27, 168.67),
            make_word("слушай", 168.73, 169.11),
            make_word("не", 169.15, 169.27),
            make_word("засыпай", 169.29, 169.91),
        ]

        context = build_context_string(words, 13)

        self.assertEqual(
            context,
            "Жди пару секунд жди нас просто жди Пару секунд до рассвета слушай не ___",
        )

    def test_rejects_question_window_with_long_intro_and_too_few_words(self):
        words = [
            make_word("Что", 179.18, 179.53),
            make_word("что", 179.59, 179.92),
            make_word("еще", 179.98, 180.28),
            make_word("произошло", 180.34, 181.20),
        ]

        is_ok, reason = question_window_has_enough_context(
            words,
            target_idx=3,
            q_start_ms=152261,
            q_end_ms=180261,
        )

        self.assertFalse(is_ok)
        self.assertEqual(reason, "leading_instrumental")

    def test_build_context_string_appends_only_missing_tail_from_repeated_target_skipped_block(self):
        words = [
            make_word("нас", 165.00, 165.20),
            make_word("пару", 165.22, 165.45),
            make_word("секунд", 165.47, 165.70),
            make_word("жди", 165.74, 165.92),
            make_word("нас", 165.96, 166.15),
            make_word("просто", 166.19, 166.42),
            make_word("жди", 166.46, 166.62),
            make_word("пару", 166.66, 166.92),
            make_word("секунд", 166.96, 167.18),
            make_word("до", 167.22, 167.36),
            make_word("рассвета", 167.40, 167.82),
            make_word("слушай", 167.86, 168.14),
            make_word(
                "засыпай",
                168.29,
                168.91,
                skipped_before=[
                    "Жди",
                    "нас",
                    "пару",
                    "секунд",
                    "жди",
                    "нас",
                    "Просто",
                    "жди",
                    "пару",
                    "секунд",
                    "до",
                    "рассвета",
                    "слушай",
                    "не",
                ],
            ),
        ]

        context = build_context_string(words, 12)

        self.assertEqual(
            context,
            "нас пару секунд жди нас просто жди пару секунд до рассвета слушай не ___",
        )

    def test_build_context_string_prefers_clean_answer_line_in_lyrics_mode(self):
        words = [
            make_word("нас", 165.00, 165.20),
            make_word("пару", 165.22, 165.45),
            make_word("секунд", 165.47, 165.70),
            make_word("жди", 165.74, 165.92),
            make_word("просто", 166.19, 166.42),
            make_word("до", 167.22, 167.36),
            make_word("рассвета", 167.40, 167.82),
            make_word("слушай", 167.86, 168.14),
            make_word(
                "засыпай",
                168.29,
                168.91,
                skipped_before=[
                    "Жди",
                    "нас",
                    "пару",
                    "секунд",
                    "жди",
                    "пару",
                    "секунд",
                    "до",
                    "рассвета",
                    "слушай",
                    "не",
                ],
            ),
        ]

        context = build_context_string(
            words,
            8,
            is_lyrics_mode=True,
            answer_line="Жди пару секунд, жди нас просто жди пару секунд до рассвета, слушай, не засыпай",
        )

        self.assertEqual(
            context,
            "Жди пару секунд, жди нас просто жди пару секунд до рассвета, слушай, не ___",
        )

    def test_build_context_string_uses_two_lyrics_lines_when_available(self):
        words = [
            make_word(
                "вдали",
                160.35,
                160.80,
                is_eol=True,
                lyrics_line_idx=10,
                lyrics_line="Поставь на повтор, ах, где-то вдали",
            ),
            make_word(
                "жди",
                166.00,
                166.20,
                lyrics_line_idx=11,
                lyrics_line="Жди пару секунд, жди нас просто жди пару секунд до рассвета, слушай, не засыпай",
            ),
            make_word(
                "засыпай",
                168.29,
                168.91,
                lyrics_line_idx=11,
                lyrics_line="Жди пару секунд, жди нас просто жди пару секунд до рассвета, слушай, не засыпай",
            ),
        ]

        context = build_context_string(
            words,
            2,
            is_lyrics_mode=True,
            answer_line="Жди пару секунд, жди нас просто жди пару секунд до рассвета, слушай, не засыпай",
        )

        self.assertEqual(
            context,
            "Поставь на повтор, ах, где-то вдали\nЖди пару секунд, жди нас просто жди пару секунд до рассвета, слушай, не ___",
        )

    def test_build_context_string_falls_back_to_official_previous_lyrics_line(self):
        words = [
            make_word("Которым", 155.00, 155.62, lyrics_line_idx=17, lyrics_line="Которым теперь плевать на любые новости"),
            make_word("теперь", 155.66, 156.06, lyrics_line_idx=17, lyrics_line="Которым теперь плевать на любые новости"),
            make_word("плевать", 156.10, 156.52, lyrics_line_idx=17, lyrics_line="Которым теперь плевать на любые новости"),
            make_word("на", 156.58, 156.76, lyrics_line_idx=17, lyrics_line="Которым теперь плевать на любые новости"),
            make_word("любые", 156.82, 157.38, lyrics_line_idx=17, lyrics_line="Которым теперь плевать на любые новости"),
            make_word("новости", 157.48, 158.62, lyrics_line_idx=17, lyrics_line="Которым теперь плевать на любые новости"),
        ]

        lyrics_text = "\n".join(
            [
                "И вот у Веры химеры и робот-пылесос",
                "Которым теперь плевать на любые новости",
            ]
        )

        context = build_context_string(
            words,
            5,
            is_lyrics_mode=True,
            answer_line="Которым теперь плевать на любые новости",
            answer_line_idx=1,
            lyrics_text=lyrics_text,
        )

        self.assertEqual(
            context,
            "И вот у Веры химеры и робот-пылесос\nКоторым теперь плевать на любые ___",
        )

    def test_build_context_string_uses_two_lines_in_general_mode_when_previous_phrase_exists(self):
        words = [
            make_word("Потерялось,", 10.00, 10.35),
            make_word("не", 10.38, 10.50),
            make_word("нашлось", 10.53, 10.95, is_eol=True),
            make_word("Позвони", 11.15, 11.55),
            make_word("еще", 11.58, 11.78),
            make_word("разок,", 11.81, 12.20),
            make_word("ты", 12.23, 12.40),
            make_word("слышишь", 12.44, 12.96),
        ]

        context = build_context_string(words, 7)

        self.assertEqual(
            context,
            "Потерялось, не нашлось\nПозвони еще разок, ты ___",
        )

    def test_build_context_string_uses_two_lines_for_short_current_phrase(self):
        words = [
            make_word("Не", 20.00, 20.18),
            make_word("грусти.", 20.20, 20.72, is_eol=True),
            make_word("Всё", 21.02, 21.28),
            make_word("отлично", 21.35, 21.92),
        ]

        context = build_context_string(words, 3)

        self.assertEqual(
            context,
            "Не грусти.\nВсё ___",
        )


    def test_separator_fragment_candidate_is_rejected_for_hyphenated_source_word(self):
        word = make_word(
            "шкипер",
            12.0,
            12.4,
            lyrics_line="Ты шкипер-бандит, а я герой",
        )

        self.assertTrue(is_separator_fragment_candidate(word))

    def test_algorithmic_choice_skips_word_that_is_only_fragment_of_hyphenated_token(self):
        words = [
            make_word(
                "шкипер",
                11.0,
                11.4,
                is_eol=True,
                segment_text="Ты шкипер-бандит",
            ),
            make_word(
                "герой",
                21.0,
                21.5,
                is_eol=True,
                segment_text="Но я настоящий герой",
            ),
        ]

        self.assertEqual(get_algorithmic_choice(words), 1)

    def test_build_question_payload_adds_track_meta_for_whisper_only_questions(self):
        payload = build_question_payload(
            question_id="abc123",
            context_str="Позвони еще разок, ты ___",
            answer_text="слышишь",
            track_meta="Руки Вверх! - Крошка моя",
            has_lyrics=False,
        )

        self.assertEqual(payload["track_meta"], "Руки Вверх! - Крошка моя")
        self.assertTrue(payload["is_asr_track"])

    def test_build_question_payload_preserves_track_meta_and_marks_lyrics_track(self):
        payload = build_question_payload(
            question_id="abc123",
            context_str="Позвони еще разок, ты ___",
            answer_text="слышишь",
            track_meta="Руки Вверх! - Крошка моя",
            has_lyrics=True,
        )

        self.assertEqual(payload["track_meta"], "Руки Вверх! - Крошка моя")
        self.assertFalse(payload["is_asr_track"])

    def test_parse_lrc_timed_lines_expands_multi_tags_and_matches_clean_lrc(self):
        raw_lrc = "\n".join(
            [
                "[00:05.00]Припев:",
                "[00:10.00][00:40.00]Город засыпает во тьме",
                "[00:15.500]1 куплет Остается свет в окне",
                "[00:20]И приходит тишина",
            ]
        )

        timed = parse_lrc_timed_lines(raw_lrc)
        cleaned = clean_lrc_lyrics(raw_lrc)

        self.assertEqual(len(timed), 4)
        self.assertEqual([item["line_idx"] for item in timed], [0, 1, 2, 3])
        self.assertEqual([item["time"] for item in timed], [10.0, 15.5, 20.0, 40.0])
        self.assertEqual(
            [item["text"] for item in timed],
            cleaned.split("\n"),
        )
        self.assertEqual(timed[1]["text"], "Остается свет в окне")

    def test_align_words_with_lrc_timings_anchors_without_drift(self):
        raw_lrc = "\n".join(
            [
                "[00:10.00]Первая строка про осень",
                "[00:15.00]Вторая строка про ветер",
                "[00:20.00]Третья строка про город",
                "[00:25.00]Четвертая строка про небо",
                "[00:30.00]Пятая строка про рассвет",
            ]
        )
        # Whisper пропустил вторую и третью строки (например, инструментал/шум),
        # но четвёртая и пятая строки должны привязаться ровно к своим LRC-индексам 3 и 4.
        whisper_words = [
            make_word("Первая", 10.1, 10.4),
            make_word("строка", 10.5, 10.9),
            make_word("про", 11.0, 11.2),
            make_word("осень", 11.3, 11.8),
            make_word("Четвертая", 25.1, 25.6),
            make_word("строка", 25.7, 26.1),
            make_word("небо", 26.4, 26.9),
            make_word("Пятая", 30.2, 30.6),
            make_word("строка", 30.7, 31.1),
            make_word("про", 31.2, 31.4),
            make_word("расвет", 31.5, 32.0),
        ]

        aligned, stats = align_words_with_lrc_timings(whisper_words, raw_lrc)

        self.assertEqual(stats["matched_line_count"], 3)
        self.assertEqual(aligned[6]["lyrics_line_idx"], 3)
        self.assertEqual(aligned[6]["word"], "небо")
        self.assertEqual(aligned[6].get("skipped_before"), ["про"])
        self.assertTrue(aligned[6]["is_eol"])
        self.assertEqual(aligned[10]["lyrics_line_idx"], 4)
        self.assertEqual(aligned[10]["word"], "рассвет")
        self.assertEqual(aligned[10]["lrc_line_window"], (30.0, 42.0))

    def test_rank_lyrics_candidates_hard_rejects_mismatched_line_idx(self):
        official_lyrics = "\n".join(
            [
                "Первая строка про ветер",
                "Вторая строка про море",
                "Третья строка про город",
                "И оставить в небе след",
                "Пятая строка про вечер",
                "Шестая строка про рассвет",
            ]
        )
        words = [
            make_word("ветер", 12.5, 13.0, is_eol=True, lyrics_line_idx=0, lyrics_line="Первая строка про ветер"),
            # Слово «след» из строки 3 ошибочно привязано к строке 4 — жёсткий отказ!
            make_word("след", 16.0, 16.5, is_eol=True, lyrics_line_idx=4, lyrics_line="Пятая строка про вечер"),
            make_word("вечер", 19.0, 19.5, is_eol=True, lyrics_line_idx=4, lyrics_line="Пятая строка про вечер"),
        ]

        ranked = rank_lyrics_candidates(official_lyrics, words)
        self.assertTrue(all(item["idx"] != 1 for item in ranked))
        self.assertEqual(ranked[0]["idx"], 2)
        self.assertEqual(ranked[0]["line_idx"], 4)

    def test_rank_lyrics_candidates_verifies_predecessor_for_unaligned_words(self):
        official_lyrics = "\n".join(
            [
                "Город спит под тихим снегом",
                "Фонари горят вдоль трассы",
                "Я иду навстречу ветру",
                "Чтобы снова встретить рассвет",
                "Утро красит крыши светом",
                "Птицы кружат над рекою",
            ]
        )
        words = [
            make_word("чужие", 13.0, 13.4),
            make_word("фонари", 13.5, 13.9),
            make_word("рассвет", 14.0, 14.5, is_eol=True),  # unaligned, wrong predecessors
            make_word("снова", 16.0, 16.4),
            make_word("встретить", 16.5, 17.0),
            make_word("рассвет", 17.1, 17.6, is_eol=True),  # unaligned, matching predecessors
            make_word("утро", 18.0, 18.4),
            make_word("светом", 18.5, 19.0, is_eol=True),
        ]

        ranked = rank_lyrics_candidates(official_lyrics, words)
        matched_indices = [item["idx"] for item in ranked if item["word"] == "рассвет"]
        self.assertNotIn(2, matched_indices)
        self.assertIn(5, matched_indices)

    def test_check_spoiler_catches_boundary_overlap_and_recent_homophone(self):
        words = [
            make_word("дорога", 28.0, 28.6),    # пересекает границу начала окна 28.3s
            make_word("другое", 35.0, 35.5),
            make_word("дорогу", 52.0, 52.5),    # близкий омофон за 4с до среза 55.85s
            make_word("дорога", 56.0, 56.5),    # целевое слово
        ]

        # Пересечение начала окна
        self.assertTrue(check_spoiler_in_question(words, 3, 28300, 55850))
        # Только омофон в последних 6 секундах перед срезом
        self.assertTrue(check_spoiler_in_question(words, 3, 30000, 55850))

        # Тот же омофон далеко (> 6с до среза) — не ложный спойлер
        far_words = [
            make_word("дорогу", 35.0, 35.5),
            make_word("другое", 45.0, 45.5),
            make_word("дорога", 56.0, 56.5),
        ]
        self.assertFalse(check_spoiler_in_question(far_words, 2, 30000, 55850))

    def test_title_word_and_chorus_penalties_in_lyrics_mode(self):
        self.assertTrue(is_title_word("батарейки", "Жуки - Батарейка (Acoustic)"))
        self.assertFalse(is_title_word("небосвод", "Жуки - Батарейка"))
        self.assertIn("батарей", extract_title_stems("Жуки - Батарейка"))

        lyrics = "\n".join(
            [
                "Холодный ветер дует в спину",
                "Опять села батарейка",
                "Опять села батарейка",
                "Опять села батарейка",
                "На старой кухне стынет чайник",
                "И светит лампа на столе",
            ]
        )
        rhyme_words = extract_rhyme_words_from_lyrics(lyrics)
        scored = score_lyrics_rhyme_candidates(rhyme_words, 6, song_meta="Жуки - Батарейка")
        by_word = {entry["word"]: score for score, entry in scored}

        self.assertIn("чайник", by_word)
        self.assertIn("батарейка", by_word)
        self.assertGreater(by_word["чайник"], by_word["батарейка"])
        self.assertLess(by_word["батарейка"], 0)

    def test_section_headers_and_post_sentence_postscripts_cleaned(self):
        self.assertEqual(_clean_lyrics_line_text("II куплет Город проснулся"), "Город проснулся")
        self.assertEqual(_clean_lyrics_line_text("2-й куплет: И снова дождь"), "И снова дождь")
        self.assertEqual(_clean_lyrics_line_text("Припев:"), "")
        self.assertEqual(_clean_lyrics_line_text("Verse 2"), "")
        self.assertEqual(_clean_lyrics_line_text("Chorus:"), "")
        self.assertEqual(_clean_lyrics_line_text("Это наш любимый припев"), "Это наш любимый припев")

        lyrics = "\n".join(
            [
                "Слова: Иванов",
                "В 1999 году всё началось",
                "И любовь от котюр мне уже не нужна. Простите",
                "«Человек... становится вампиром». Аббат",
                "Одиночество",
            ]
        )
        rhymes = extract_rhyme_words_from_lyrics(lyrics)
        self.assertEqual([item["word"] for item in rhymes], ["нужна", "вампиром"])
        self.assertEqual(rhymes[0]["line"], "И любовь от котюр мне уже не нужна")

    def test_calculate_timings_snaps_past_leading_instrumental_gap(self):
        words = [
            make_word("вступление", 28.5, 29.0),
            make_word("слова", 29.2, 29.6),
            make_word("внутри", 29.8, 30.2),
            make_word("куплета", 30.4, 31.0),
            make_word("звучат", 31.2, 31.8),
            make_word("ярко", 32.0, 32.5),
            make_word("ответ", 50.0, 50.6, is_eol=True),
        ]

        q_times, _a_times = calculate_timings(words, 6)
        self.assertEqual(q_times[0], 28250)
        self.assertGreaterEqual(q_times[1] - q_times[0], 20000)
        is_ok, reason = question_window_has_enough_context(words, 6, q_times[0], q_times[1])
        self.assertTrue(is_ok, reason)

    def test_parse_lrc_timed_lines_edge_cases(self):
        self.assertEqual(parse_lrc_timed_lines(""), [])
        self.assertEqual(
            parse_lrc_timed_lines("[ar:Artist]\n[ti:Title]\n[offset:500]\n"),
            [],
        )
        raw_lrc = "\n".join(
            [
                "[ar:Группа]",
                "[ti:Песня]",
                "[offset:500]",
                "[00:10.5]Строка один десятая",
                "[00:10.50]Строка два сотая",
                "[00:10.500]Строка три тысячная",
            ]
        )
        timed = parse_lrc_timed_lines(raw_lrc)
        self.assertEqual(len(timed), 3)
        self.assertEqual([item["time"] for item in timed], [10.5, 10.5, 10.5])
        self.assertEqual([item["line_idx"] for item in timed], [0, 1, 2])
        self.assertEqual(
            [item["text"] for item in timed],
            ["Строка один десятая", "Строка два сотая", "Строка три тысячная"],
        )

    def test_unmatched_remapped_line_is_treated_as_unaligned_in_rank_and_score(self):
        official_lyrics = "\n".join(
            [
                "Город спит под тихим снегом",
                "Фонари горят вдоль трассы",
                "Я иду навстречу ветру",
                "Чтобы снова встретить рассвет",
                "Утро красит крыши светом",
                "Птицы кружат над рекою",
            ]
        )
        # Слово "рассвет" лежит на unmatched-строке с ложным индексом 3 (совпадает
        # с official line 3), но предшествующие слова чужие -> должно отбрасываться!
        words = [
            make_word("чужие", 13.0, 13.4, lyrics_line_idx=3, lyrics_line="чужие фонари рассвет"),
            make_word("фонари", 13.5, 13.9, lyrics_line_idx=3, lyrics_line="чужие фонари рассвет"),
            make_word("рассвет", 14.0, 14.5, is_eol=True, lyrics_line_idx=3, lyrics_line="чужие фонари рассвет"),
            make_word("утро", 15.0, 15.4, lyrics_line_idx=4, lyrics_line="Утро красит крыши светом"),
            make_word("красит", 15.5, 15.9, lyrics_line_idx=4, lyrics_line="Утро красит крыши светом"),
            make_word("светом", 16.0, 16.5, is_eol=True, lyrics_line_idx=4, lyrics_line="Утро красит крыши светом"),
        ]
        for i in range(3):
            words[i]["lyrics_line_unmatched"] = True
        for i in range(3, 6):
            words[i]["lyrics_line_unmatched"] = False

        ranked = rank_lyrics_candidates(official_lyrics, words)
        self.assertTrue(all(item["idx"] != 2 for item in ranked))
        self.assertEqual(ranked[0]["idx"], 5)

        score_matched = logic["_score_occurrence"](words, 5, expected_line_idx=4)
        words[5]["lyrics_line_unmatched"] = True
        score_unmatched = logic["_score_occurrence"](words, 5, expected_line_idx=4)
        self.assertEqual(score_matched - score_unmatched, 35)

    def test_duplicate_rhyme_word_in_same_line_is_rejected(self):
        lyrics = "\n".join(
            [
                "Город засыпает в тишине",
                "Ветер тихо шепчет о весне",
                "Огонь горит и снова яркий огонь",
                "Чтобы снова встретить рассвет",
                "Утро красит крыши светом",
                "Птицы кружат над рекою",
            ]
        )
        rhymes = extract_rhyme_words_from_lyrics(lyrics)
        self.assertNotIn("огонь", [item["word"] for item in rhymes])

        # Если на одной выровненной строке ASR выдал слово-ответ дважды (повтор),
        # раннее вхождение idx должно пропускаться, а приниматься только последнее.
        words = [
            make_word("чтобы", 13.0, 13.3, lyrics_line_idx=3, lyrics_line="Чтобы снова встретить рассвет"),
            make_word("рассвет", 13.4, 13.9, lyrics_line_idx=3, lyrics_line="Чтобы снова встретить рассвет"),
            make_word("встретить", 14.0, 14.4, lyrics_line_idx=3, lyrics_line="Чтобы снова встретить рассвет"),
            make_word("рассвет", 14.5, 15.0, is_eol=True, lyrics_line_idx=3, lyrics_line="Чтобы снова встретить рассвет"),
            make_word("утро", 15.5, 15.9, lyrics_line_idx=4, lyrics_line="Утро красит крыши светом"),
            make_word("светом", 16.0, 16.5, is_eol=True, lyrics_line_idx=4, lyrics_line="Утро красит крыши светом"),
        ]
        ranked = rank_lyrics_candidates(lyrics, words)
        rassvet_indices = [item["idx"] for item in ranked if item["word"] == "рассвет"]
        self.assertEqual(rassvet_indices, [3])

    def test_build_context_string_skips_headers_years_and_attributions_in_previous_line(self):
        lyrics_text = "\n".join(
            [
                "Тёплый ветер дует с юга",
                "Припев:",
                "Слова: Иванов",
                "В 1999 году всё началось",
                "Чтобы снова встретить рассвет",
            ]
        )
        words = [
            make_word("Чтобы", 20.0, 20.3, lyrics_line_idx=4, lyrics_line="Чтобы снова встретить рассвет"),
            make_word("снова", 20.4, 20.7, lyrics_line_idx=4, lyrics_line="Чтобы снова встретить рассвет"),
            make_word("встретить", 20.8, 21.2, lyrics_line_idx=4, lyrics_line="Чтобы снова встретить рассвет"),
            make_word("рассвет", 21.3, 21.8, is_eol=True, lyrics_line_idx=4, lyrics_line="Чтобы снова встретить рассвет"),
        ]

        context = build_context_string(
            words,
            3,
            is_lyrics_mode=True,
            answer_line="Чтобы снова встретить рассвет",
            answer_line_idx=4,
            lyrics_text=lyrics_text,
        )
        self.assertEqual(
            context,
            "Тёплый ветер дует с юга\nЧтобы снова встретить ___",
        )

        # Fallback _find_previous_lyrics_line также игнорирует заголовки, года и атрибуции
        words_with_prev = [
            make_word("юга", 15.0, 15.4, is_eol=True, lyrics_line_idx=0, lyrics_line="Тёплый ветер дует с юга"),
            make_word("Иванов", 16.0, 16.4, is_eol=True, lyrics_line_idx=2, lyrics_line="Слова: Иванов"),
            make_word("началось", 17.0, 17.4, is_eol=True, lyrics_line_idx=3, lyrics_line="В 1999 году всё началось"),
            *words,
        ]
        context_fallback = build_context_string(
            words_with_prev,
            6,
            is_lyrics_mode=True,
            answer_line="Чтобы снова встретить рассвет",
        )
        self.assertEqual(
            context_fallback,
            "Тёплый ветер дует с юга\nЧтобы снова встретить ___",
        )

    def test_context_has_answer_spoiler_blocks_hyphenated_and_previous_line_leaks(self):
        self.assertTrue(
            context_has_answer_spoiler(
                "В то подводное царство, в котором я и живу\nДа, я бандит-амфибия, амфибия я и ___",
                "бандит",
            )
        )
        self.assertTrue(
            context_has_answer_spoiler(
                "Слово не воробей вылетит — пойдешь на хуй\nНе плюй в колодец — на хуй ___",
                "пойдёшь",
            )
        )
        self.assertFalse(
            context_has_answer_spoiler(
                "Боль, это боль, как её ты не ___",
                "назови",
            )
        )

    def test_check_spoiler_in_question_catches_hyphenated_subword(self):
        words = [
            make_word("да", 20.0, 20.3),
            make_word("я", 20.4, 20.6),
            make_word("бандит-амфибия", 20.7, 21.8),
            make_word("амфибия", 22.0, 22.7),
            make_word("я", 22.8, 23.0),
            make_word("и", 23.1, 23.3),
            make_word("бандит", 23.5, 24.1, is_eol=True),
        ]
        self.assertTrue(check_spoiler_in_question(words, 6, 15000, 23350))

    def test_repetitive_vocalization_filter(self):
        for bad in ("Айнананана", "лалалала", "хахахаха", "нанана", "таратаратара"):
            with self.subTest(bad=bad):
                self.assertTrue(_is_repetitive_vocalization(bad))
        for good in ("длинношеее", "обороноспособность", "деревья", "гемоглобин", "попятам"):
            with self.subTest(good=good):
                self.assertFalse(_is_repetitive_vocalization(good))


if __name__ == "__main__":
    unittest.main()
