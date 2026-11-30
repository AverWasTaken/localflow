"""Spoken-style questions for the calculator: what should be calculated, what should not, and what needs live data.

Used offline by tests/test_unit_calc_status.py (routing: each CALC question reaches the calculator, NOT and LIVE
never do) and by scripts/calc_eval.py, which sends them through the real local model and checks the numbers.

Each CALC entry is (question, expected): the answer counts as correct when one of the expected numbers appears in
it (within 0.5 %, or 0.011), or one of the expected strings does (case-insensitive). A callable gives the
expected values for ``today`` (date questions).
"""
import datetime as dt


def _days_until_christmas(today):
    d = dt.date(today.year, 12, 25)
    if d < today:
        d = dt.date(today.year + 1, 12, 25)
    return [(d - today).days]


def _in_90_days(today):
    d = today + dt.timedelta(days=90)
    return [f"{d:%B} {d.day}", d.isoformat(), f"{d.month}/{d.day}"]



def _days_left_in_year(today):
    n = (dt.date(today.year, 12, 31) - today).days
    return [n, n + 1]


def _weeks_until_valentines(today):
    d = dt.date(today.year, 2, 14)
    if d < today:
        d = dt.date(today.year + 1, 2, 14)
    n = (d - today).days
    return [round(n / 7, 2), n // 7]


CALC = [
    ("what's 17 times 23", [391]),
    ("what is 15% of 240", [36]),
    ("what's a 20% tip on 63.50", [12.70]),
    ("how much is 1250 divided by 7", [178.57]),
    ("what's the square root of 2025", [45]),
    ("what is 2 to the power of 16", [65536]),
    ("what is 3.5 squared", [12.25]),
    ("what's 18 percent off 79 dollars", [64.78]),
    ("if I split 147 dollars four ways how much does each person pay", [36.75]),
    ("how many centimeters is 5 feet 11 inches", [180.34]),
    ("convert 10 kilometers to miles", [6.21]),
    ("how many pounds is 72 kilograms", [158.73]),
    ("what's 350 fahrenheit in celsius", [176.67]),
    ("what's 20 degrees celsius in fahrenheit", [68]),
    ("how many ounces in 3 pounds", [48]),
    ("how many cups are in a gallon", [16]),
    ("what is 60 miles per hour in kilometers per hour", [96.56]),
    ("how fast is 100 kph in mph", [62.14]),
    ("how many megabytes is 3.5 gigabytes", [3500, 3584]),
    ("how many bytes in a kilobyte", [1000, 1024]),
    ("how long does it take to download 4 gigabytes at 50 megabits per second",
     [640, 10.67, 655.36, 10.92, 687.19, 11.45, "10 minutes 40", "10 min 40"]),
    ("how many days until christmas", _days_until_christmas),
    ("what day of the week is July 4th 2027", [f"{dt.date(2027, 7, 4):%A}"]),
    ("how many days between March 3 and June 17", [106]),
    ("what's the date 90 days from today", _in_90_days),
    ("how many weeks are in 200 days", [28.57]),
    ("how many seconds are in a day", [86400]),
    ("how many minutes is 3.5 hours", [210]),
    ("what's the average of 12, 15, 19 and 22", [17]),
    ("what's the median of 4, 9, 2, 7 and 5", [5]),
    ("what's the sum of 45, 67, 89 and 12", [213]),
    ("what's the standard deviation of 2, 4, 4, 4, 5, 5, 7 and 9", [2, 2.14]),
    ("if I invest 5000 dollars at 4 percent interest compounded yearly how much will I have after 10 years",
     [7401.22]),
    ("what's the monthly payment on a 20000 dollar loan at 6 percent for 5 years", [386.66]),
    ("how many inches in 2 meters", [78.74]),
    ("how many feet are in a mile", [5280]),
    ("how much is a dozen eggs at 30 cents each", [3.60, 360]),
    ("what percent of 80 is 18", [22.5]),
    ("how many hours are in a week", [168]),
    ("what is 7 factorial", [5040]),
    ("I ran 5 kilometers in 27 minutes what was my pace per mile", [8.69, "8:41", "8 minutes 41", "8 min 41"]),
    ("how many liters is 2 gallons", [7.57]),
]

# written after the fixes and not tuned against: measured by scripts/calc_eval.py only, never asserted in the unit
# tests (a miss here is a finding, not a test failure)
CALC_FRESH = [
    ("what's 12.5 percent of 880", [110]),
    ("how many grams are in 2.5 pounds", [1133.98]),
    ("what's 98.6 fahrenheit in celsius", [37]),
    ("how many miles is 42.195 kilometers", [26.22]),
    ("how many minutes are in 2.75 hours", [165]),
    ("if a shirt costs 40 dollars and is 25 percent off what's the price", [30]),
    ("what's the average of 88, 92, 79 and 95", [88.5]),
    ("how many days are left in the year", _days_left_in_year),
    ("what's 3 to the power of 7", [2187]),
    ("how many tablespoons are in a cup", [16]),
    ("how many square feet is 50 square meters", [538.2]),
    ("what's the cube root of 343", [7]),
    ("how much is 15 percent tax on 230 dollars", [34.5, 264.5]),
    ("how many weeks until valentine's day", _weeks_until_valentines),
    ("I drove 320 miles on 11 gallons what's my mileage", [29.09]),
]

NOT_CALC = [
    "what's the capital of Australia", "who wrote Pride and Prejudice", "why is the sky blue",
    "what's your favorite movie", "is pineapple good on pizza", "what does ephemeral mean",
    "how do I reverse a list in python", "who was the first president of the united states",
    "what year did world war 2 end", "how tall is the eiffel tower in feet",
    "what is the mode of 2 player games", "who won the 2018 world cup", "what happened in 1969",
]

# need live data a script doesn't have: never calculated (looked up when web search is on)
LIVE = [
    "how much is 100 dollars in euros", "what's the price of apple stock", "how much is one bitcoin worth",
    "what time is it in Tokyo", "what was the percent change in inflation in 2022",
    "what is the percent of 2023 GDP spent on defense", "what's the range of 2024 electric cars",
]


def expected(spec, today=None):
    return spec(today or dt.date.today()) if callable(spec) else spec
