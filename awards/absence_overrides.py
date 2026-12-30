"""Your own absence estimates: they win over the injury report, in the notebook and in the morning job alike.

Each line: "Player": (games he'll miss, the date you set it[, the date the length was public]). The third date matters only
for recomputing past days (pipeline/recompute_history.py): leave it off when the length was known from the start. Counted down as his team plays and dropped at 0, so a
line expires on its own (awards.add_absences). It also stops counting once he plays in a game after the date you set: if he
is hurt again, set a new date. Ranges use the midpoint at 3.5 games a week. Review weekly.
Edit and save; the next notebook run or morning job reads it fresh (awards.load_overrides).
"""

OVERRIDES = {
    "Coby White": (10, "2026-12-29"),            # left groin strain: out at least two weeks (Hornets, Dec 29); user, Dec 29: 10 games (ORL through GSW Jan 13 and UTA Jan 14)
    "De'Anthony Melton": (2, "2026-12-28"),     # knee tendinitis; still out after the Dec 24 count ran out (Dec 27 alert); user, Dec 28: 2 more games
    "DeMar DeRozan": (54, "2026-12-24"),         # away from the Nuggets while both sides work on parting ways (ESPN, Dec 24); user: rest of season (54 = every DEN game left after 16-12). Stops counting if he plays for a new team
    "Keegan Murray": (5, "2026-12-23"),         # left ankle capsulitis, MRI clean (Kings, Dec 23): out, re-evaluated in ~1 week; user: 5 games (DAL, UTA, PHI, BKN, PHX)
    "Jaylon Tyson": (6, "2026-12-23"),          # right ankle (Cavs, Dec 23): out tonight at WAS, 7-10 days then re-evaluated; user: 6 games (WAS, WAS, BOS, LAC, CHA, HOU)
    "Jalen Williams": (80, "2026-10-25"),        # ankle/fibula surgery: out for the season (80 = every OKC game from Oct 25)
    "Cason Wallace": (80, "2026-10-25"),         # labrum surgery: out for the season (80 = every OKC game from Oct 25)
    "Kyrie Irving": (1, "2026-12-28"),           # left knee soreness (Dec 21); still out after the Dec 20 count ran out (Dec 27 alert); user, Dec 28: 1 more game. Dec 29: listed out vs MIA (injury management), day-to-day per May; user: keep 1
    "Goga Bitadze": (57, "2026-12-20"),          # ruptured left pectoral tendon (Dec 20): out for the season (57 = every ORL game left after 13-12)
    "Scottie Barnes": (5, "2026-12-28"),         # right knee hyperextension: missed 4 (Dec 20-26), Dec 28 report "at least 1 more week"; user, Dec 28: 5 more games
    "Aaron Wiggins": (6, "2026-12-28"),         # left Achilles tendinitis: progressing, re-evaluated in 7-10 days (Hawks, Dec 28); user, Dec 28: 6 more games
    "Ajay Mitchell": (55, "2026-12-19"),         # torn left ACL + MCL (Thunder, Dec 19): out for the season, OKC 14-13
    "GG Jackson": (40, "2026-11-14"),            # out about three months
    "Anthony Edwards": (40, "2026-10-27"),       # arthroscopic right knee injury: 8-10 weeks
    "Chet Holmgren": (35, "2026-10-26"),         # patella tendon tear 8-10 weeks
    "Kon Knueppel": (26, "2026-11-4"),          # left hamstring sprain: 3-6 weeks; no timetable as of Dec 10 (SI): +10 games
    "CJ McCollum": (17, "2026-11-16"),           # left calf sprain: 4-6 weeks; missed 17, returns Dec 29 vs CHI (user, Dec 29)
    "Jimmy Butler": (45, "2026-10-20"),          # torn ACL: 12 months
    "Paolo Banchero": (8, "2026-12-21"),         # right high ankle sprain: non-contact work only, no return date (Sweeney, Dec 14); user: 8 games from tonight vs SAC
    "Kawhi Leonard": (60, "2026-10-24"),          # left knee swelling 4 months; Dec 17: arthroscopic knee surgery, re-evaluated in 2 months
    "Nolan Traore": (31, "2026-11-20"),          # right hamstring strain: re-evaluated in 8-10 weeks
    "Tyrese Haliburton": (17, "2026-12-18"),     # re-aggravated left hamstring strain (Shams, Dec 18): "several weeks"; same strain cost 5 weeks earlier; Dec 18: rehab with Dr. Heiderscheit, update in ~3 weeks: re-check ~Jan 8
    "Kristaps Porzingis": (82, "2026-10-20"),    # stepped away (Nov 6), not expected back; not retired, still tradable
    "Cade Cunningham": (8, "2026-12-28"),          # right knee tendinopathy: on-court work, status update in two weeks (Pistons, Dec 26); user, Dec 28: 8 more games
    "Moses Moody": (40, "2026-10-20"), #torn patella tendon: 8-9 months
    "Myles Turner": (25, "2026-11-30"), # right MCL sprain: 6-8 weeks
    "Bradley Beal": (40, "2026-10-20"), # right knee inflammation: indefinitely
    "Jordan Miller": (82, "2026-10-20"), # torn leftrotator cuff: 7-8 months,
    "Mouhamed Gueye": (10, "2026-12-28"),       # fractured left foot: re-evaluated in about 2 weeks (Hawks, Dec 28); user, Dec 28: 10 more games
    "Dereck Lively II": (10, "2026-12-21"),     # right foot: cleared for full contact Dec 21, no game date; user: 10 games, conservative (injury prone)
    "Mark Williams": (50, "2026-10-20"), # torn left labrum: 5-6 months
    "Shaedon Sharpe": (60, "2026-10-20"), #torn meniscus: 6-7 months
    "Quenton Jackson": (40, "2026-12-4"), # Jones fracture: 10-12 weeks
    "Damian Lillard": (0, "2026-12-29"),           # right calf: cleared by the fitness-to-play panel, aiming to play Dec 29 vs BKN (Shams); user, Dec 29: 0
    # "Jaylen Brown": (8, "2026-11-26"), # left hamstring sprain: 3-4 weeks
    "Keldon Johnson": (15, "2026-12-10"), # right hamstring sprain: 3-4 weeks
    "Ty Jerome": (15, "2026-12-10"), # moderate right hamstring sprain: 3-4 weeks
    "Franz Wagner": (4, "2026-12-30"),  # left ankle sprain, MRI clean: missed 9 (Dec 13-29); Dec 27 report "unlikely this week, next week a possibility"; user, Dec 30: 4 more games (back ~Jan 7 vs CLE)
    "Jalen Johnson": (6, "2026-12-28"),         # left ankle sprain: on-court work, re-evaluated in 7-10 days (Hawks, Dec 28); user, Dec 28: 6 more games
    "De'Aaron Fox": (20, "2026-12-13"), # right hamstring sprain: 5-6 weeks
    "Jalen Duren": (3, "2026-12-28"),              # hamstring: out since Dec 16 (6 straight), ESPN est. Dec 30; user, Dec 28: 3 more games
    "Stephen Curry": (1, "2026-12-29"),           # right knee bone bruise; missed Dec 28 at PHX; listed out Wed Dec 30 vs HOU (user, Dec 29: 1 game)
    "Jonathan Kuminga": (12, "2026-12-28"),        # right shoulder AC joint sprain: ESPN says 3-4 weeks (10-14 MIN games from Dec 28); user, Dec 28: 12 games
    "Darryn Peterson": (5, "2026-12-28"),          # adductor: re-evaluated in one week (Dec 26); user, Dec 28: 5 more games
    "Joan Beringer": (8, "2026-12-16"), # left knee sprain: 1-2 weeks
    "PJ Washington": (8, "2026-12-16"), # left finger sprain: 1-2 weeks
}

# Estimates taken out or replaced since: (games, the date set, the first day it no longer held). Used only to recompute past
# days (pipeline/recompute_history.py), so the days he was out still count him out. Never read for today. A player out twice gets a list of them.
PAST = {
    "Jaren Jackson Jr.": (30, "2026-10-26", "2026-12-14"),
    "Jerami Grant": (13, "2026-11-19", "2026-12-12"),
    "Tobias Harris": (30, "2026-10-20", "2026-12-13"),
    "Zach LaVine": (15, "2026-11-24", "2026-12-13"),
    "Caleb Wilson": (17, "2026-11-11", "2026-12-16"),
    "Cameron Boozer": [(12, "2026-11-20", "2026-12-16"), (5, "2026-12-16", "2026-12-21")],    # two spells: a list
    "Paolo Banchero": (25, "2026-10-24", "2026-12-21"),
    "Damian Lillard": (10, "2026-11-26", "2026-12-21"),
    "Donte DiVincenzo": (45, "2026-10-20", "2026-12-21"),
    "Dereck Lively II": (41, "2026-10-20", "2026-12-21"),
    "Jrue Holiday": (3, "2026-12-16", "2026-12-19"),
}


# The injury, in a few words, for the site's "why it moved" lines (optional; players left out just say "out N games").
INJURY = {
    "Coby White": "left groin strain",
    "De'Anthony Melton": "knee tendinitis",
    "DeMar DeRozan": "released by the Nuggets",
    "Joel Embiid": "left ankle sprain and bone bruise",
    "Kyrie Irving": "left knee soreness",
    "Paolo Banchero": "right high ankle sprain",
    "Damian Lillard": "right calf",
    "Jalen Duren": "hamstring",
    "Stephen Curry": "right knee bone bruise",
    "Jonathan Kuminga": "right shoulder AC joint sprain",
    "Goga Bitadze": "ruptured left pectoral tendon",
    "Ajay Mitchell": "torn left ACL and MCL",
    "Aaron Wiggins": "left Achilles tendinitis",
    "Scottie Barnes": "hyperextended right knee",
}
