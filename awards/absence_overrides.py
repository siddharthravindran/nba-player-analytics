"""Your own absence estimates: they win over the injury report, in the notebook and in the morning job alike.

Each line: "Player": (games he'll miss, the date you set it[, the date the length was public]). The third date matters only
for recomputing past days (pipeline/recompute_history.py): leave it off when the length was known from the start. Counted down as his team plays and dropped at 0, so a
line expires on its own (awards.add_absences). It also stops counting once he plays in a game after the date you set: if he
is hurt again, set a new date. Ranges use the midpoint at 3.5 games a week. Review weekly.
Edit and save; the next notebook run or morning job reads it fresh (awards.load_overrides).
"""

OVERRIDES = {
    "De'Anthony Melton": (2, "2026-12-24"),     # knee tendinitis; misses his sixth straight on Christmas (report Dec 24, BBRef had him day-to-day); user: 2 games
    "DeMar DeRozan": (54, "2026-12-24"),         # away from the Nuggets while both sides work on parting ways (ESPN, Dec 24); user: rest of season (54 = every DEN game left after 16-12). Stops counting if he plays for a new team
    "Keegan Murray": (5, "2026-12-23"),         # left ankle capsulitis, MRI clean (Kings, Dec 23): out, re-evaluated in ~1 week; user: 5 games (DAL, UTA, PHI, BKN, PHX)
    "Jaylon Tyson": (6, "2026-12-23"),          # right ankle (Cavs, Dec 23): out tonight at WAS, 7-10 days then re-evaluated; user: 6 games (WAS, WAS, BOS, LAC, CHA, HOU)
    "Jalen Williams": (80, "2026-10-25"),        # ankle/fibula surgery: out for the season (80 = every OKC game from Oct 25)
    "Cason Wallace": (80, "2026-10-25"),         # labrum surgery: out for the season (80 = every OKC game from Oct 25)
    "Joel Embiid": (7, "2026-12-20"),            # left ankle sprain/bone bruise (Dec 20): out Mon vs CHA, re-evaluated in a week; 7 = through Jan 1 at MIL (user: expects extra caution)
    "Kyrie Irving": (3, "2026-12-20"),           # left knee soreness (Dec 21): out Tue at GSW, Wed at SAC; Dec 25: also ruled out Sat Dec 26 vs PHX (fifth straight missed); user: 3 games
    "Goga Bitadze": (57, "2026-12-20"),          # ruptured left pectoral tendon (Dec 20): out for the season (57 = every ORL game left after 13-12)
    "Scottie Barnes": (5, "2026-12-19"),         # right knee hyperextension, no structural damage (Dec 20): out at least a week, then re-evaluated; user: 5 games (HOU, WAS, MEM, ORL, NOP)
    "Aaron Wiggins": (10, "2026-12-19"),         # left Achilles tendinitis (Hawks, Dec 19): re-evaluated in 10-14 days
    "Ajay Mitchell": (55, "2026-12-19"),         # torn left ACL + MCL (Thunder, Dec 19): out for the season, OKC 14-13
    "GG Jackson": (40, "2026-11-14"),            # out about three months
    "Anthony Edwards": (40, "2026-10-27"),       # arthroscopic right knee injury: 8-10 weeks
    "Chet Holmgren": (35, "2026-10-26"),         # patella tendon tear 8-10 weeks
    "Kon Knueppel": (26, "2026-11-4"),          # left hamstring sprain: 3-6 weeks; no timetable as of Dec 10 (SI): +10 games
    "Caleb Wilson": (8, "2026-12-16"),          # fractured hand, surgery: not cleared for contact as of Dec 13 (Hoops Rumors)
    "CJ McCollum": (20, "2026-11-16"),           # left calf sprain: 4-6 weeks
    "Jimmy Butler": (45, "2026-10-20"),          # torn ACL: 12 months
    "Paolo Banchero": (8, "2026-12-21"),         # right high ankle sprain: non-contact work only, no return date (Sweeney, Dec 14); user: 8 games from tonight vs SAC
    "Kawhi Leonard": (60, "2026-10-24"),          # left knee swelling 4 months; Dec 17: arthroscopic knee surgery, re-evaluated in 2 months
    "Nolan Traore": (31, "2026-11-20"),          # right hamstring strain: re-evaluated in 8-10 weeks
    "Tyrese Haliburton": (17, "2026-12-18"),     # re-aggravated left hamstring strain (Shams, Dec 18): "several weeks"; same strain cost 5 weeks earlier; Dec 18: rehab with Dr. Heiderscheit, update in ~3 weeks: re-check ~Jan 8
    "Kristaps Porzingis": (82, "2026-10-20"),    # stepped away (Nov 6), not expected back; not retired, still tradable
    "Cade Cunningham": (20 ,"2026-11-23", "2026-12-10"), # right knee tendinopathy, 4-6 weeks; length not announced until about Dec 10
    "Donte DiVincenzo": (2, "2026-12-21"),      # torn Achilles: missed Dec 21 PHX and Dec 23 at MIL; season debut Fri Dec 25 vs OKC (Shams, Dec 24); user: 2 games (was 10)
    "Moses Moody": (40, "2026-10-20"), #torn patella tendon: 8-9 months
    "Myles Turner": (25, "2026-11-30"), # right MCL sprain: 6-8 weeks
    "Bradley Beal": (40, "2026-10-20"), # right knee inflammation: indefinitely
    "Jordan Miller": (82, "2026-10-20"), # torn leftrotator cuff: 7-8 months,
    "Mouhamed Gueye": (35, "2026-10-20"), # fractured left foot: 8-10 weeks
    "Dereck Lively II": (10, "2026-12-21"),     # right foot: cleared for full contact Dec 21, no game date; user: 10 games, conservative (injury prone)
    "Mark Williams": (50, "2026-10-20"), # torn left labrum: 5-6 months
    "Shaedon Sharpe": (60, "2026-10-20"), #torn meniscus: 6-7 months
    "Quenton Jackson": (40, "2026-12-4"), # Jones fracture: 10-12 weeks
    "Damian Lillard": (5, "2026-12-21"), # right calf: says no clot, but the league's fitness-to-play panel has to clear him, no ruling yet (Dec 21); user: 5 games from tonight at BKN
    # "Jaylen Brown": (8, "2026-11-26"), # left hamstring sprain: 3-4 weeks
    "Keldon Johnson": (15, "2026-12-10"), # right hamstring sprain: 3-4 weeks
    "Ty Jerome": (15, "2026-12-10"), # moderate right hamstring sprain: 3-4 weeks
    "Franz Wagner": (10, "2026-12-13"), # left ankle sprain, MRI clean: re-evaluated in 7-10 days (ESPN); 10 is my estimate, not back at re-eval
    "Jalen Johnson": (10, "2026-12-13"), # left ankle sprain, MRI clean: re-evaluated in 10-14 days (ESPN); 10 is my estimate, not back at re-eval
    "De'Aaron Fox": (20, "2026-12-13"), # right hamstring sprain: 5-6 weeks
    "Darryn Peterson": (8, "2026-12-14"), # strained groin: 1-2 weeks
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
    "De'Anthony Melton": "knee tendinitis",
    "DeMar DeRozan": "away from the team, role dispute",
    "Joel Embiid": "left ankle sprain and bone bruise",
    "Kyrie Irving": "left knee soreness",
    "Paolo Banchero": "right high ankle sprain",
    "Damian Lillard": "right calf",
    "Goga Bitadze": "ruptured left pectoral tendon",
    "Ajay Mitchell": "torn left ACL and MCL",
    "Aaron Wiggins": "left Achilles tendinitis",
    "Scottie Barnes": "hyperextended right knee",
}
