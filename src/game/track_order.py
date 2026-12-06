"""Ordering questions from equal, consecutive player submissions."""
from collections import deque
import random
import re
from urllib.parse import urlparse


def _question_artist(q):
    if not isinstance(q, dict):
        return ""
    meta = str(q.get("track_meta") or "")
    if " - " not in meta:
        return ""
    return meta.split(" - ", 1)[0].strip().lower()


def avoid_adjacent_artists(questions):
    """Return a new list placing questions so adjacent items avoid repeating the same non-empty artist."""
    if len(questions) <= 1:
        return list(questions)

    buckets = {}
    first_pos = {}
    for idx, q in enumerate(questions):
        artist = _question_artist(q)
        key = artist if artist else (None, idx)
        if key not in buckets:
            buckets[key] = deque()
            first_pos[key] = idx
        buckets[key].append(q)

    result = []
    prev_artist = ""
    while buckets:
        candidates = [k for k in buckets if not (prev_artist and k == prev_artist)]
        if not candidates:
            candidates = list(buckets.keys())
        best_key = min(candidates, key=lambda k: (-len(buckets[k]), first_pos[k]))
        q = buckets[best_key].popleft()
        if not buckets[best_key]:
            del buckets[best_key]
        result.append(q)
        prev_artist = best_key if isinstance(best_key, str) else ""
    return result


def player_blocks(urls, player_count=0):
    if type(player_count) is not int or player_count < 0:
        raise ValueError('Количество игроков должно быть целым неотрицательным числом.')
    if not player_count:
        return {}
    tracks = [str(url).strip() for url in urls if str(url).strip()]
    if not tracks or len(tracks) % player_count:
        raise ValueError('Количество ссылок должно делиться на число игроков без остатка.')
    size = len(tracks) // player_count
    owners = {}
    for index, url in enumerate(tracks):
        parsed = urlparse(url)
        match = re.fullmatch(r'/(?:album/\d+/)?track/(\d+)/?', parsed.path)
        if parsed.scheme not in ('http', 'https') or parsed.hostname not in ('music.yandex.ru', 'music.yandex.com', 'music.yandex.by', 'music.yandex.kz', 'music.yandex.uz') or not match:
            raise ValueError('Для перемешивания по игрокам нужны ссылки на отдельные треки, не альбомы или плейлисты.')
        # A duplicate belongs to its first submitter; boundaries never shift.
        owners.setdefault(match.group(1), index // size)
    return owners


def mix_player_questions(groups, rng=None):
    """Keep every question, avoiding adjacent owners and adjacent artists whenever possible."""
    rng = rng or random
    pools = [list(group) for group in groups]
    for pool in pools:
        rng.shuffle(pool)
    artist_counts = {}
    for pool in pools:
        for q in pool:
            artist = _question_artist(q)
            if artist:
                artist_counts[artist] = artist_counts.get(artist, 0) + 1
    result, previous, repeats = [], None, 0
    prev_artist = ""
    while any(pools):
        available = [i for i, pool in enumerate(pools) if pool and i != previous]
        if not available:
            available = [i for i, pool in enumerate(pools) if pool]
        largest = max(len(pools[i]) for i in available)
        tied = [i for i in available if len(pools[i]) == largest]
        if prev_artist:
            diff_artist_owners = [
                i for i in tied
                if any(_question_artist(q) != prev_artist for q in pools[i])
            ]
            if diff_artist_owners:
                tied = diff_artist_owners
        owner = rng.choice(tied)
        repeats += owner == previous
        pool = pools[owner]
        candidates = [
            idx for idx, q in enumerate(pool)
            if not (prev_artist and _question_artist(q) == prev_artist)
        ]
        if not candidates:
            candidates = list(range(len(pool)))
        chosen_idx = max(
            candidates,
            key=lambda idx: (artist_counts.get(_question_artist(pool[idx]), 0), idx),
        )
        q = pool.pop(chosen_idx)
        chosen_artist = _question_artist(q)
        if chosen_artist:
            artist_counts[chosen_artist] -= 1
        result.append(q)
        previous = owner
        prev_artist = chosen_artist
    return result, repeats
