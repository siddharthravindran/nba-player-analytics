"""Corrections to Basketball-Reference's 2026-27 payrolls, and the bonuses the aprons count.

Source: the 30 team cap sheets on capsheets.com, read Dec 16, 2026. With these, every team's payroll plus bonuses matches its
sheet's apron total within $500. Basketball-Reference is updated about once a month and guesses some raises,
leaves some signed players blank, and keeps some players who are gone.
Review after any trade, signing or waiver, and start over next season: nothing here applies to another season's salaries,
except the later years given in MISSING.
"""
SEASON = "2026-27"
AS_OF = "2026-12-16"

# {player as Basketball-Reference writes him: his real 2026-27 cap hit}
SALARIES = {
    'Luguentz Dort': 17_722_222,            # ATL; the page has 18,222,222
    'Blake Wesley': 1_590_716,              # IND (prorated minimum); the page has 1,604,793. capsheets.com, Dec 28
    'Dorian Finney-Smith': 14_196_974,      # ATL; the page has 13,335,000
    'Aaron Wiggins': 8_831_776,             # ATL; the page has 9,224,300
    'Moritz Wagner': 9_000_000,             # BKN; the page has 9,268,293
    'Keon Ellis': 9_000_000,                # BKN; the page has 8,780,488
    'Coby White': 26_811_593,               # CHA; the page has 22,839,506
    'Nic Claxton': 23_320_738,              # CHI; the page has 23,147,727
    'Zach Collins': 8_500_000,              # CHI; the page has 8,292,683
    'Aaron Gordon': 32_818_618,             # LAC since Dec 16 (his trade bonus raised it from 31,978,037); the page has 33,658,037
    'Derrick Jones Jr.': 10_828_407,        # DEN since Dec 16 (capsheets, Dec 18); the page has 10,476,190. With 10,476,190 the
                                            # Clippers' side of the Gordon trade missed matching by $188K, though it went through
    'Kevin Huerter': 9_507_042,             # DET; the page has 8,333,333
    "De'Anthony Melton": 6_064_000,         # GSW; the page has 5,477,000
    'Tari Eason': 14_053_356,               # HOU; the page has 14,051,724
    'Luka Dončić': 49_488_300,              # LAL; the page has 49,800,000
    'Walker Kessler': 30_108_821,           # LAL; the page has 30,232,558
    'Quinten Post': 9_000_000,              # MEM; the page has 8,285,714
    'Jordan Hawkins': 6_343_013,            # MEM; the page has 7,021,895
    'Lawson Lovering': 140_771,             # MEM; the page has 125,581
    'Bam Adebayo': 49_488_300,              # MIA; the page has 49,800,000
    'Tim Hardaway Jr.': 6_065_000,          # MIA; the page has 6,500,000
    'Damian Lillard (waived)': 21_311_053,  # MIL; the page has 22,516,603
    'Kyle Kuzma': 20_490_152,               # MIL; the page has 20,345,152
    'LaMelo Ball': 41_240_250,              # MIN; the page has 40,770,520
    'Bones Hyland': 2_449_421,              # MIN; the page has 2,845,883
    'Bennedict Mathurin': 7_500_000,        # NOP; the page has 7,804,878
    'Saddiq Bey': 6_557_080,                # NOP; the page has 6,440,678
    'Landry Shamet': 5_490_967,             # NYK; the page has 5,357,143
    'Jose Alvarado': 4_439_656,             # NYK; the page has 4,500,000
    'Mohamed Diawara': 2_622_139,           # NYK; the page has 2,232,143
    'Jalen Williams': 41_240_250,           # OKC; the page has 41,500,000
    'Chet Holmgren': 41_240_250,            # OKC; the page has 41,500,000
    'Paolo Banchero': 41_240_250,           # ORL; the page has 41,500,000
    'Jonathan Isaac': 2_449_421,            # ORL: waived ($8M still owed, below) and re-signed at the minimum
    'Joel Embiid': 57_985_752,              # PHI; the page has 58,100,000
    'Jaylen Brown': 57_736_350,             # PHI; the page has 57,078,728
    'Dillon Brooks': 20_992_727,            # PHX; the page has 19,992,727
    'Robert Williams': 14_000_000,          # POR; the page has 13,968,254
    "De'Aaron Fox": 49_488_300,             # SAS; the page has 49,800,000
    'Devin Vassell': 27_500_000,            # SAS; the page has 27,000,000
    'Keldon Johnson': 18_000_000,           # SAS; the page has 17,500,000
    'Julian Champagnie': 15_350_000,        # SAS; the page has 13,888,889
    'Jusuf Nurkić': 11_458_333,             # UTA; the page has 10,576,923
    'Mo Bamba': 3_506_659,                  # UTA; the page has 3,286,399
    'Tony Bradley': 886_741,                # UTA; the page has 2,449,421
}

# On the payroll but not on the page: (BBR_ID, player, team, {season: (salary, option)}). Added only while the page lacks him.
MISSING = [
    # Dec 25, 2026: waived by Milwaukee, signed with Portland for the minimum. Cap hit is an estimate: the 2-year minimum
    # (2,449,421) prorated for 107 of 174 days; check against capsheets.com when it updates
    ('trentga02', 'Gary Trent Jr.', 'POR', {'2026-27': (1520330, '')}),   # capsheets.com, Dec 28 (was our estimate, 1,506,252: one day of proration less)
    ('jacksqu01', 'Quenton Jackson', 'IND', {'2026-27': (2584539, ''), '2027-28': (2930000, 'team')}),
    ('cardwdy01', 'Dylan Cardwell', 'SAC', {'2026-27': (2150917, ''), '2027-28': (2530000, 'non-guaranteed'), '2028-29': (2740000, 'team')}),
    ('vukcetr01', 'Tristan Vukčević', 'WAS', {'2026-27': (3000000, ''), '2027-28': (3000000, 'team')}),
]

# Money owed to waived players that the page leaves out: (player, team, dollars)
DEAD_MONEY = [
    ('Jonathan Isaac', 'ORL', 8_000_000),
    ('Kam Jones', 'CHI', 1_075_459),
    ('Orlando Robinson', 'CHI', 211_257),
    ('Dwight Powell', 'DAL', 1_000_000),
    ('Jonas Valančiūnas', 'DEN', 666_667),
    ('Blake Wesley', 'LAC', 140_771),
    ('Cameron Christie', 'LAC', 91_000),
    ('Drew Eubanks', 'NYK', 15_000),
    ('Dalen Terry', 'OKC', 105_629),
    ('DeMar DeRozan', 'SAC', 3_333_334),
    ('Gary Trent Jr.', 'MIL', 15_200_000),     # waived Dec 25, 2026 (no buyout reported): this season's salary
]

# Waived players the page still lists as on the roster: (player, team, {season: dead money $}). His contract rows go; what
# the team still owes stays as dead money, season by season. Checked against capsheets.com, Dec 28, 2026.
WAIVED = [
    ('John Konchar', 'MIN', {'2026-27': 2_055_000, '2027-28': 2_055_000}),
    ('Cam Whitmore', 'CLE', {'2026-27': 1_819_437, '2027-28': 1_819_437}),
    ('Ricky Rubio', 'CLE', {'2026-27': 424_672}),
    ('Drew Peterson', 'CHI', {'2026-27': 204_169}),          # partly guaranteed; his 2027-28 team option is gone
    ('Didi Louzada', 'POR', {'2026-27': 268_032}),          # stretched dead money from an old waiver
    # the other 24 teams, same check (Dec 28). Later seasons: the rest of a fully guaranteed deal, as the page has it
    ('Devin Carter', 'ATL', {'2026-27': 5_158_080}),
    ('Rob Dillingham', 'CHO', {'2026-27': 6_889_320}),
    ('Ryan Nembhard', 'CHO', {'2026-27': 2_150_917}),
    ('JaVale McGee', 'DAL', {'2026-27': 2_208_856, '2027-28': 2_208_856}),
    ('DeMar DeRozan', 'DEN', {'2026-27': 2_449_421}),
    ('Gary Harris', 'DET', {'2026-27': 3_815_861}),
    ('Johni Broome', 'LAC', {'2026-27': 2_150_917}),
    ('Dalton Knecht', 'LAL', {'2026-27': 4_201_080}),
    ('Jordan Hawkins', 'MEM', {'2026-27': 6_343_013}),
    ("D'Angelo Russell", 'MEM', {'2026-27': 5_969_250}),
    ('Cole Anthony', 'MEM', {'2026-27': 3_700_000, '2027-28': 3_700_000}),
    ('Micah Peavy', 'MEM', {'2026-27': 2_150_917}),
    ('Mamadi Diakite', 'MEM', {'2026-27': 464_050}),
    ('Lawson Lovering', 'MEM', {'2026-27': 140_771}),
    ('Taj Gibson', 'NOP', {'2026-27': 148_828}),
    ('Nassir Little', 'PHO', {'2026-27': 3_107_143, '2027-28': 3_107_143, '2028-29': 3_107_143}),
    ('E.J. Liddell', 'PHO', {'2026-27': 706_898}),
    ('Mason Plumlee', 'SAC', {'2026-27': 646_088}),
    ('Tony Bradley', 'UTA', {'2026-27': 886_741}),
    ('Walter Clayton', 'MEM', {'2026-27': 4_190_520}),       # capsheets: Walter Clayton Jr.
]

# Contracts cut short by the league but still on the team's cap: (BBR_ID, team, last season he's paid). The later seasons
# stay on the payroll as dead money, not as his salary.
VOIDED = [
    ('trentga02', 'MIL', '2026-27'),    # Dec 19, 2026: salary-cap circumvention ruling; amended to 1 year, $15.2M, full 4-year deal counts
]

# Said on the site, so a change that's only an absence (a missing pick, a shorter contract) is explained
CONTRACT_NOTES = {
    'Gary Trent Jr.': "Waived by the Bucks and signed with Portland for the minimum (Dec 25). Before that, a league penalty (Dec 19) cut his Bucks deal to this season; all $64M still counts on the Bucks' cap as dead money",
}
TEAM_NOTES = {
    'MIL': ("Dec 19, 2026, for Gary Trent Jr. salary-cap circumvention: the Bucks lost their own 2031 and 2032 "
            "1st-round picks and were fined $15M. Trent's 4-year, $64M deal was cut to this season ($15.2M); the other $48.8M, "
            "through 2029-30, still counts on their cap as dead money. They waived him Dec 25, so this season's $15.2M is dead money too. With no 1st of their own in 2027, 2029 or 2032, the "
            "Stepien rule leaves a 2033 1st as the only one they can trade."),
}

# On the page but not on the payroll: (player, team)
GONE = [
    ('Pat Connaughton', 'CHO'),         # not on the cap sheet or the roster
    ('Nicolas Batum', 'LAC'),           # retired Sep 21; the Clippers had declined his option
    ('Pete Nance', 'MIL'),              # not on the cap sheet
    ('Haywood Highsmith', 'PHO'),       # not on the cap sheet or the roster
    ('Gary Trent Jr.', 'MIL'),          # waived Dec 25, 2026; signed with Portland (MISSING), his $15.2M stays (DEAD_MONEY)
]

# Bonuses judged unlikely to be earned: left out of the cap and tax, counted by both aprons. They move with the player.
BONUSES = {
    'Luguentz Dort': 1_000_000,     # ATL
    'Aaron Wiggins': 392_524,       # ATL
    'Jordan Poole': 4_250_000,      # BKN
    "Royce O'Neale": 500_000,       # CHA
    'Isaac Okoro': 1_772_221,       # CHI
    'Nic Claxton': 542_896,         # CHI
    'Caleb Martin': 1_344_585,      # DAL
    'Cameron Johnson': 3_937_500,   # DEN
    'Aaron Gordon': 1_680_000,      # DEN
    'Moses Moody': 500_000,         # GSW
    'Obi Toppin': 480_000,          # IND
    'Quinten Post': 1_350_000,      # MEM
    'Isaiah Stewart': 1_000_000,    # MEM
    'Tyler Herro': 2_500_000,       # MIL
    'Kyle Kuzma': 2_275_000,        # MIL
    'Jaden McDaniels': 1_000_000,   # MIN
    'Donte DiVincenzo': 750_000,    # MIN
    'Saddiq Bey': 232_804,          # NOP
    'Kenrich Williams': 500_000,    # OKC
    'Desmond Bane': 1_324_430,      # ORL
    'Dejounte Murray': 2_436_001,   # PHX
    'Domantas Sabonis': 2_600_000,  # SAC
    "De'Andre Hunter": 1_250_000,   # SAC
    'Devin Vassell': 1_700_000,     # SAS
    'Keldon Johnson': 1_000_000,    # SAS
    'RJ Barrett': 3_598_209,        # TOR
    'Immanuel Quickley': 2_500_000, # TOR
    'Jakob Poeltl': 500_000,        # TOR
}

# Minimum-contract charges: a minimum contract signed by a free agent with few years counts at the two-year veteran minimum.
# Part of team salary for the cap, the tax and both aprons (with them Denver is $9.5M over the tax after the Gordon trade,
# as Bobby Marks has it, Dec 16, 2026).
APRON_EXTRA = {'BKN': 260_173, 'CHA': 260_173, 'DAL': 264_304, 'DEN': 1_091_658, 'MIA': 260_173, 'SAC': 260_173, 'TOR': 264_304, 'UTA': 346_895}


# Traded player exceptions: {team: [(the player whose trade made it, amount, expires)]}, from the 30 capsheets.com team pages,
# read Dec 18, 2026. An exception takes in one player whose salary fits in it, with nothing sent back; it can't be combined
# with a salary going out, using one hard-caps the team at the first apron, and a team over the second can't use one.
# Review after any trade that makes or uses one.
EXCEPTIONS_AS_OF = "2026-12-18"
EXCEPTIONS = {
    'ATL': [('Vit Krejci', 2_349_578, '2027-02-01'), ('Luke Kennard', 2_168_224, '2027-02-05'), ('Ryan Nembhard', 2_150_917, '2027-09-22'), ('Trae Young', 1_357_993, '2027-01-09')],
    'BOS': [('Anfernee Simons', 27_678_571, '2027-02-05'), ('Jaylen Brown', 2_952_348, '2027-07-06'), ('Xavier Tillman', 2_546_674, '2027-02-05'), ('Josh Minott', 2_378_870, '2027-02-05'), ('Chris Boucher', 2_296_274, '2027-02-05')],
    'CHA': [('LaMelo Ball', 40_770_520, '2027-07-06'), ('Buddy Hield', 9_658_536, '2027-09-26'), ('Collin Sexton', 8_200_962, '2027-02-04'), ('Dorian Finney-Smith', 4_538_438, '2027-09-22'), ('Mason Plumlee', 2_296_274, '2027-02-04'), ('Tyus Jones', 110_680, '2027-02-05')],
    'CLE': [('Max Strus', 16_660_836, '2027-08-20'), ('Lonzo Ball', 10_000_000, '2027-02-05'), ("De'Andre Hunter", 1_439_674, '2027-02-01')],
    'DAL': [('Anthony Davis', 7_004_114, '2027-02-05'), ('Jaden Hardy', 2_909_520, '2027-02-05'), ('Ryan Nembhard', 2_150_917, '2027-07-19')],
    'DEN': [('Peyton Watson', 10_232_558, '2027-08-20'), ('Aaron Gordon', 7_501_847, '2027-12-16'), ('Hunter Tyson', 2_221_677, '2027-02-05'), ('Zeke Nnaji', 1_781_800, '2027-12-16')],
    'DET': [('Isaiah Stewart', 15_000_000, '2027-07-08'), ('Marcus Sasser', 5_198_983, '2027-07-08')],
    'GSW': [('Trayce Jackson-Davis', 2_221_677, '2027-02-05')],
    'HOU': [('Dorian Finney-Smith', 13_335_000, '2027-07-06')],
    'IND': [('Kam Jones', 1_075_459, '2027-06-24')],
    'LAC': [('Kawhi Leonard', 3_168_490, '2027-09-14'), ('Kobe Brown', 2_654_880, '2027-02-05'), ('Ivica Zubac', 1_314_427, '2027-02-05'), ('John Collins', 339_164, '2027-07-08'), ('Chris Paul', 145_357, '2027-02-05')],
    'MEM': [('Jaren Jackson Jr.', 28_872_920, '2027-02-03'), ('Ja Morant', 2_163_172, '2027-06-29')],
    'MIL': [('Giannis Antetokounmpo', 25_456_566, '2027-07-06'), ('Bobby Portis', 85_673, '2027-07-06')],
    'MIN': [('Mike Conley Jr.', 10_774_038, '2027-02-03'), ('Rob Dillingham', 6_576_120, '2027-02-05')],
    'NOP': [('Trey Murphy', 11_500_000, '2027-12-11'), ('Jordan Hawkins', 7_021_895, '2027-09-08'), ('Jose Alvarado', 4_500_000, '2027-02-05')],
    'NYK': [('Dalen Terry', 899_118, '2027-02-05'), ('Guerschon Yabusele', 100_882, '2027-02-05')],
    'OKC': [('Luguentz Dort', 17_722_222, '2027-07-19'), ('Isaiah Joe', 11_323_006, '2027-07-06'), ('Ousmane Dieng', 6_670_882, '2027-02-04'), ('Aaron Wiggins', 5_764_638, '2027-07-06')],
    'ORL': [('Tyus Jones', 7_000_000, '2027-02-04')],
    'PHI': [('Jared McCain', 4_221_360, '2027-02-04'), ('Eric Gordon', 2_296_274, '2027-02-05'), ('Johni Broome', 2_150_917, '2027-07-28')],
    'PHX': [('Nick Richards', 5_000_000, '2027-02-05'), ('Dejounte Murray', 3_466_095, '2027-12-04'), ('Nigel Hayes-Davis', 2_048_494, '2027-02-05')],
    'POR': [('Kris Murray', 3_132_000, '2027-02-04')],
    'SAC': [('Dario Saric', 5_426_400, '2027-02-01'), ('Devin Carter', 5_173_720, '2027-06-30'), ('Nique Clifford', 3_263_400, '2027-11-08')],
    'TOR': [('Ochai Agbaji', 6_383_525, '2027-02-05')],
    'UTA': [('Walker Kessler', 15_056_444, '2027-07-08'), ('Jock Landale', 2_296_274, '2027-02-05')],
    'WAS': [('Jaden Hardy', 6_000_000, '2027-07-07'), ("D'Angelo Russell", 5_969_250, '2027-07-08')],
}
