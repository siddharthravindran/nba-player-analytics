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
    'Dorian Finney-Smith': 14_196_974,      # ATL; the page has 13,335,000
    'Aaron Wiggins': 8_831_776,             # ATL; the page has 9,224,300
    'Moritz Wagner': 9_000_000,             # BKN; the page has 9,268,293
    'Keon Ellis': 9_000_000,                # BKN; the page has 8,780,488
    'Coby White': 26_811_593,               # CHA; the page has 22,839,506
    'Nic Claxton': 23_320_738,              # CHI; the page has 23,147,727
    'Zach Collins': 8_500_000,              # CHI; the page has 8,292,683
    'Aaron Gordon': 31_978_037,             # DEN; the page has 33,658,037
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
]

# On the page but not on the payroll: (player, team)
GONE = [
    ('Pat Connaughton', 'CHO'),         # not on the cap sheet or the roster
    ('Nicolas Batum', 'LAC'),           # retired Sep 21; the Clippers had declined his option
    ('Pete Nance', 'MIL'),              # not on the cap sheet
    ('Haywood Highsmith', 'PHO'),       # not on the cap sheet or the roster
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
