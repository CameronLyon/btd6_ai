"""The latest tower rewards, as one block of text for the stats channel.

Each line is one tower from the game just graded:

    Tack Shooter (2-0-0): 1.96 + 7.5 = 9.46, slot 5, 50 pops per $1,000 per round over 5 rounds

The first number is what that tower's buy and upgrades were already worth.
The middle number is the reward or the fine just added to those clicks.
The result is the new total. The previous game's lines are replaced, not kept.
"""
import json
import os
import re
import time

_PLACED = re.compile(
    r"([a-z0-9_]+)@(\d+)\[(\d)(\d)(\d)\]\s+(-?\d+)\s+pops\s+\(([-\d.]+)/\$k/rd\)")
_ZERO = re.compile(r"([a-z0-9_]+)@(\d+)\s+\((-?[\d.]+),\s+\$\d+\)")
_BELOW = re.compile(r"below tier \d+:.*?punished \((-?[\d.]+) each\): (.+)$")
_SLOT = re.compile(r"([a-z0-9_]+)@(\d+)")
_GRADE = re.compile(r"([a-z0-9_]+)@(\d+)\s+([+-][\d.]+)\s+\(([\d.]+)/\$k/rd,\s+(\d+)\s+rounds\)")
_MORE = re.compile(r"and (\d+) more")
_QUIET = re.compile(r"(\d+) towers? with 0 pops scored 0(?::\s*([^|]+))?")
_LOST = re.compile(r"lost to ([A-Za-z]+): ([-+][\d.]+) shared by (\d+) towers?")
# The grade paid for a build: 0.15 per pop/$1,000/round, and never more than 20.
REWARD_PER_EFF = 0.15
REWARD_CAP = 20.0


def pretty(name):
    return str(name).replace("_", " ").title()


def reward_for_eff(eff):
    """The reward a build is paid for this popping rate. Same cap the grader uses."""
    try:
        eff = float(eff)
    except (TypeError, ValueError):
        return 0.0
    if eff <= 0:
        return 0.0
    return min(REWARD_CAP, REWARD_PER_EFF * eff)


def num(value):
    value = float(value)
    if abs(value) < 5e-4:
        return "0"
    sign = "-" if value < 0 else ""
    text = ("%.2f" % abs(value)).rstrip("0").rstrip(".")
    return sign + text


def format_reward_line(name, path, old, delta, reason):
    """CURRENT + or - REWARD = NEW, REASON. The equation is the sum of that tower's clicks."""
    new = float(old) + float(delta)
    sign = "+" if float(delta) >= 0 else "-"
    return "%s (%s): %s %s %s = %s, %s" % (
        name, path, num(old), sign, num(abs(float(delta))), num(new), reason)


def stored_return(agent, steps):
    """Sum of the stored returns on these clicks, before this grading changes them.

    0 when the agent has no replay (a test) or those clicks have already fallen out of it.
    """
    if not hasattr(agent, "return_at"):
        return 0.0
    total = 0.0
    found = False
    for step in steps:
        value = agent.return_at(int(step))
        if value is None:
            continue
        found = True
        total += float(value)
    return total if found else 0.0


def touch(rows, baselines, tw, name, path, points, reason):
    """Add `points` to this tower's line. The first call remembers the value from before the grade."""
    key = id(tw)
    row = rows.get(key)
    if row is None:
        row = {
            "tw": tw,
            "name": name,
            "path": path,
            "old": float(baselines.get(key, 0.0)),
            "delta": 0.0,
            "reasons": [],
            "slot": int(getattr(tw, "slot", 0)),
        }
        rows[key] = row
    row["delta"] += float(points)
    if reason and reason not in row["reasons"]:
        row["reasons"].append(reason)
    return row


def render_reward_update(rows):
    """The whole message. Empty means this game had nothing to grade."""
    rows = list(rows or [])
    if not rows:
        return "No tower rewards on the last game."
    ordered = sorted(rows, key=lambda row: (-float(row["delta"]), row["name"], int(row.get("slot", 0))))
    lines = []
    for row in ordered:
        reason = "; ".join(row.get("reasons") or []) or "graded"
        lines.append(format_reward_line(row["name"], row["path"], row["old"], row["delta"], reason))
    return "\n".join(lines)


def split_reward_pages(text, limit=1900):
    """Every line, in order. A long update continues on the next page instead of being cut off."""
    limit = max(80, int(limit))
    lines = (text or "").splitlines()
    if not lines:
        return [""]
    # Later pages start with "Continued (N)", so the body of every page leaves room for that.
    body_limit = max(40, limit - len("Continued (99)") - 1)
    pages = []
    buf = []
    used = 0

    def flush():
        nonlocal buf, used
        if buf:
            pages.append("\n".join(buf))
        buf = []
        used = 0

    for line in lines:
        # Keep each tower on one line. A single line longer than a page is the only time it is cut.
        if len(line) <= body_limit:
            if buf and used + 1 + len(line) > body_limit:
                flush()
            extra = 1 if buf else 0
            buf.append(line)
            used += extra + len(line)
            continue
        piece = line
        while piece:
            if buf:
                flush()
            buf.append(piece[:body_limit])
            piece = piece[body_limit:]
            flush()
    flush()
    if len(pages) <= 1:
        return pages or [""]
    out = [pages[0]]
    for index, page in enumerate(pages[1:], 2):
        out.append("Continued (%d)\n%s" % (index, page))
    return out


def clip_reward_text(text, limit=1900):
    """The first page. Prefer split_reward_pages when every line has to be shown."""
    return split_reward_pages(text, limit)[0]


def _undo_average(new, count, sample):
    """The score before this game was folded in, and how much this game moved it.

    The notebook keeps one running average. With a single reading, the whole score is this game.
    """
    new = float(new)
    count = int(count)
    sample = float(sample)
    if count <= 1:
        return 0.0, new
    alpha = max(0.3, 1.0 / count)
    if alpha >= 0.999:
        return 0.0, new
    old = (new - alpha * sample) / (1.0 - alpha)
    return old, new - old


def last_pops_report(log_path):
    """The last finished game's pop line. Empty while a log has no finished game.

    Reading the tail is enough: the line is written once, when the game ends, so a game
    that is still being played does not change it.
    """
    if not log_path or not os.path.isfile(log_path):
        return ""
    try:
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as fh:
            fh.seek(max(0, size - 500_000))
            raw = fh.read().decode("utf-8", "replace")
    except OSError:
        return ""
    found = ""
    for line in raw.splitlines():
        if "pops (last sample)" in line:
            found = line
    return found


def _combination_reward(saved, sample_eff, grade_points):
    """(old reward, how this game moved it). Both numbers are the reward paid, not the pop rate.

    The first time a build is seen, the whole reward is what this game paid.
    After that, the saved reward is the grade for its average pop rate, and this game moves that.
    """
    try:
        sample_eff = float(sample_eff)
    except (TypeError, ValueError):
        sample_eff = 0.0
    known = isinstance(saved, (list, tuple)) and len(saved) >= 2
    if known and int(saved[1]) <= 1 and grade_points is not None:
        return 0.0, float(grade_points)
    if known:
        old_eff, _moved = _undo_average(saved[0], saved[1], sample_eff)
        old = reward_for_eff(old_eff)
        new = reward_for_eff(float(saved[0]))
        return old, new - old
    if grade_points is not None:
        return 0.0, float(grade_points)
    if sample_eff <= 0:
        return 0.0, 0.0
    return 0.0, reward_for_eff(sample_eff)


def lines_from_report(report, knowledge=None):
    """Lines for the last finished game: saved score, how this game moved it, and why."""
    report = report or ""
    mark = report.find("pops (last sample)")
    if mark < 0:
        return ""
    report = report[mark:]
    book = {}
    if isinstance(knowledge, dict):
        raw = knowledge.get("build_eff")
        if isinstance(raw, dict):
            book = raw
    fines = {}
    for name, slot, amount in _ZERO.findall(report):
        fines[(name, slot)] = -abs(float(amount))
    below = _BELOW.search(report)
    below_slots = set()
    below_amount = 0.0
    if below:
        below_amount = abs(float(below.group(1)))
        for name, slot in _SLOT.findall(below.group(2).split(" | ")[0]):
            below_slots.add((name, slot))
    grades = {}
    if "grade:" in report:
        grade_part = report.split("grade:", 1)[1].split("|", 1)[0]
        for name, slot, points, eff, rounds in _GRADE.findall(grade_part):
            grades[(name, slot)] = (float(points), float(eff), int(rounds))
    quiet = _QUIET.search(report)
    rows = []
    seen = set()
    placed = set()
    for name, slot, a, b, c, pops, eff in _PLACED.findall(report):
        path = "%s-%s-%s" % (a, b, c)
        key = (name, slot, path)
        if key in seen:
            continue
        seen.add(key)
        placed.add((name, slot))
        grade = grades.get((name, slot))
        points = grade[0] if grade else None
        rounds = grade[2] if grade else None
        if rounds:
            reasons = ["slot %s, %s pops over %d rounds" % (slot, pops, rounds)]
        else:
            reasons = ["slot %s, %s pops" % (slot, pops)]
        if points is not None and not (isinstance(book.get("%s|%s" % (name, path)), (list, tuple)) and int(book["%s|%s" % (name, path)][1]) <= 1):
            reasons.append("paid %s this game" % num(points))
        if (name, slot) in fines:
            reasons.append("popped nothing, fined %s" % num(abs(fines[(name, slot)])))
        if (name, slot) in below_slots and below_amount:
            reasons.append("fined %s for staying below tier 3" % num(below_amount))
        saved = book.get("%s|%s" % (name, path))
        if int(pops) <= 0 and points is None:
            old, delta = 0.0, 0.0
        else:
            old, delta = _combination_reward(saved, eff, points)
        rows.append({
            "name": pretty(name), "path": path, "old": old, "delta": delta,
            "reasons": reasons, "slot": int(slot),
        })
    for (name, slot), amount in fines.items():
        if (name, slot) in placed:
            continue
        reasons = ["popped nothing, fined %s" % num(abs(amount))]
        delta = amount
        if (name, slot) in below_slots and below_amount:
            reasons.append("fined %s for staying below tier 3" % num(below_amount))
            delta -= below_amount
        rows.append({
            "name": pretty(name), "path": "slot %s" % slot, "old": 0.0, "delta": delta,
            "reasons": reasons, "slot": int(slot),
        })
    for (name, slot), (points, eff, rounds) in grades.items():
        if (name, slot) in placed:
            continue
        rows.append({
            "name": pretty(name), "path": "slot %s" % slot, "old": 0.0, "delta": points,
            "reasons": ["slot %s, %s per $1,000 per round over %d rounds" % (slot, num(eff), rounds)],
            "slot": int(slot),
        })
    if quiet and quiet.group(2):
        for name, slot in _SLOT.findall(quiet.group(2)):
            if (name, slot) in placed or (name, slot) in grades:
                continue
            rows.append({
                "name": pretty(name), "path": "slot %s" % slot, "old": 0.0, "delta": 0.0,
                "reasons": ["slot %s, popped nothing, so this scores 0" % slot],
                "slot": int(slot),
            })
            placed.add((name, slot))
    if not rows and not quiet and not _LOST.search(report):
        return ""
    text = render_reward_update(rows) if rows else ""
    tail = []
    if quiet and not quiet.group(2):
        n = int(quiet.group(1))
        tail.append("%d tower%s popped nothing and scored 0" % (n, "" if n == 1 else "s"))
    lost = _LOST.search(report)
    if lost:
        n_lost = int(lost.group(3))
        tail.append("lost to %s: %s shared by %d tower%s that could not pop it" % (
            lost.group(1), num(float(lost.group(2))), n_lost, "" if n_lost == 1 else "s"))
    if tail:
        text = (text + "\n" if text else "") + "\n".join(tail)
    return text


def last_game_text(log_path, knowledge=None):
    """The reward message for the last finished game, or a short note when there is not one yet."""
    report = last_pops_report(log_path)
    text = lines_from_report(report, knowledge)
    if text:
        return "Last finished game\n" + text
    return "No finished game yet. This fills in when a game ends and the scores are updated."


def with_weight_note(text, model_path):
    """Add the time the weights were last written. A later save changes this line."""
    if not text or not model_path:
        return text or ""
    try:
        when = time.strftime("%H:%M", time.localtime(os.path.getmtime(model_path)))
    except OSError:
        return text
    line = "Weights saved at %s." % when
    if text.endswith(line):
        return text
    return text + "\n" + line


def publish_text(runs, text):
    """Replace the file the Discord stats channel reads. The previous text is not kept."""
    if not runs or not text:
        return ""
    from .livefeed import ui_dir
    path = os.path.join(ui_dir(runs), "reward_update.json")
    prev_seq = 0
    try:
        with open(path, encoding="utf-8") as fh:
            prev = json.load(fh)
        if isinstance(prev, dict):
            prev_seq = int(prev.get("seq") or 0)
    except (OSError, ValueError, TypeError):
        prev_seq = 0
    payload = {"seq": prev_seq + 1, "ts": time.time(), "text": text}
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, path)
    except OSError:
        return ""
    return text


def learned_summary(knowledge, limit=8):
    """What the network has actually kept. It is a neural net, so this is not an equation.

    Recent game scores, banned placements, and startups that are not reused.
    """
    knowledge = knowledge or {}
    if not isinstance(knowledge, dict):
        knowledge = {
            "score_log": getattr(knowledge, "score_log", None) or [],
            "placement_bans": getattr(knowledge, "placement_bans", None) or {},
            "open_dud": getattr(knowledge, "open_dud", None) or {},
            "games": getattr(knowledge, "games", None) or {},
        }
    lines = ["Scores come from rounds, lives, and the win or loss. Tower pops are recorded as facts."]
    games = knowledge.get("games") or {}
    if isinstance(games, dict) and games.get("n"):
        lines.append("Games recorded: %s." % games.get("n"))
    scores = knowledge.get("score_log") or []
    if isinstance(scores, list) and scores:
        lines.append("Recent game scores (oldest first):")
        for row in scores[-limit:]:
            if isinstance(row, dict):
                lines.append("  " + str(row.get("text") or row.get("total") or row))
            else:
                lines.append("  " + str(row))
    else:
        lines.append("No finished-game scores saved yet.")
    prices = knowledge.get("place_cost") or {}
    if isinstance(prices, dict) and prices:
        lines.append("Measured placement prices: %d." % len(prices))
    return "\n".join(lines)


def publish(env, rows):
    """Replace the file the Discord bot reads. No feed (tests, a stopped panel) writes nothing."""
    feed = getattr(env, "feed", None)
    runs = getattr(feed, "runs", None) if feed is not None else None
    if not runs:
        return ""
    return publish_text(runs, render_reward_update(rows))
