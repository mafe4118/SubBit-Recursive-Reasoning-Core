"""Generate frozen LittleBit-Core-Bench v1.0 (420 items) and audit against all training data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.chat_data import CORE_CHAT_EXAMPLES
from src.streaming_data import (
    CORE_MULTI_TURN_EXAMPLES,
    TOOL_SEARCH_EXAMPLES,
    build_diverse_search_examples,
    build_math_examples,
)
from src.tokenizer import SimpleTokenizer

BENCH_OUT = ROOT / "benchmarks" / "littlebit_core_bench.json"


def _build_invented_facts() -> list[dict]:
    raw = [
        ("inv_01", "Velmora is the capital city of the island nation of Zorblax, and it was founded near a crystal bay.", "What is the capital city of Zorblax?", ["velmora"], " Velmora.", " Solmara."),
        ("inv_02", "Master Corvin spent thirty years crafting silver compasses in his workshop behind the clocktower.", "What did Master Corvin craft in his workshop?", ["compass", "compasses"], " Silver compasses.", " Brass lanterns."),
        ("inv_03", "Every autumn, hikers climb Kestrel Peak to watch the golden lantern festival from the stone lookout.", "When do hikers climb Kestrel Peak?", ["autumn", "fall"], " Every autumn.", " Every winter."),
        ("inv_04", "During the Bramblewood Festival, villagers bake honey bread and race wooden boats down the creek.", "What do villagers race down the creek during the Bramblewood Festival?", ["boat", "boats"], " Wooden boats.", " Paper kites."),
        ("inv_05", "Sora kept a quiet blue sparrow named Pip that always perched on her shoulder while she painted.", "What was the name of Sora's blue sparrow?", ["pip"], " Pip.", " Kip."),
        ("inv_06", "Mirabel Bakery closes every Wednesday afternoon so the bakers can prepare fresh sourdough starter.", "On which day does Mirabel Bakery close in the afternoon?", ["wednesday"], " Wednesday.", " Thursday."),
        ("inv_07", "In the valley of Oakhaven, farmers harvest bright amber pears before the first frost arrives.", "What fruit do farmers harvest in Oakhaven?", ["pear", "pears"], " Amber pears.", " Green plums."),
        ("inv_08", "The Glass Ferry crosses Mirror Lake using silent wooden paddles instead of a noisy engine.", "What does the Glass Ferry use to cross Mirror Lake?", ["paddle", "paddles"], " Wooden paddles.", " Canvas sails."),
        ("inv_09", "Professor Lindon keeps a rare brass telescope in the attic of the Old Observatory.", "Where does Professor Lindon keep the brass telescope?", ["attic"], " In the attic.", " In the cellar."),
        ("inv_10", "At Dawnlight Station, the northern train departs promptly at six o'clock every morning.", "What time does the northern train depart from Dawnlight Station?", ["six", "6"], " At six o'clock.", " At nine o'clock."),
        ("inv_11", "The weavers of Tanglewood dye their winter scarves using crushed blueberries from the ridge.", "What do the weavers of Tanglewood use to dye their scarves?", ["blueberry", "blueberries"], " Crushed blueberries.", " Crushed blackberries."),
        ("inv_12", "Captain Merrik sailed a sturdy cedar schooner called the Seaward Star across the bay.", "What was the name of Captain Merrik's schooner?", ["seaward"], " The Seaward Star.", " The Harbor Gull."),
        ("inv_13", "Inside the Whispering Library, visitors must wear soft felt slippers so footsteps stay quiet.", "What must visitors wear inside the Whispering Library?", ["slipper", "slippers"], " Felt slippers.", " Leather boots."),
        ("inv_14", "Every spring, the town of Greendale plants marigolds along the stone bridge.", "What flowers does Greendale plant along the stone bridge?", ["marigold", "marigolds"], " Marigolds.", " Daffodils."),
        ("inv_15", "Young apprentice Bram carved tiny wooden owls out of fallen birch branches.", "What animals did apprentice Bram carve out of birch branches?", ["owl", "owls"], " Tiny owls.", " Small foxes."),
        ("inv_16", "The Moonstone Inn serves warm cinnamon porridge to travelers arriving after sunset.", "What does the Moonstone Inn serve to travelers after sunset?", ["porridge"], " Cinnamon porridge.", " Roasted chestnuts."),
        ("inv_17", "Guards at the Iron Gate ring a copper bell whenever a merchant wagon approaches.", "What do guards at the Iron Gate ring when a wagon approaches?", ["bell"], " A copper bell.", " A silver horn."),
        ("inv_18", "Nurse Hale grows peppermint leaves in clay pots on the clinic windowsill.", "What plant does Nurse Hale grow on the clinic windowsill?", ["peppermint"], " Peppermint.", " Chamomile."),
        ("inv_19", "The Clockmaker's Guild meets on the top floor of the Granite Hall every Tuesday.", "Where does the Clockmaker's Guild meet every Tuesday?", ["granite"], " At the Granite Hall.", " At the Marble Hall."),
        ("inv_20", "A gentle river called the Silverthread winds through the pine meadows east of Alderton.", "What is the name of the river east of Alderton?", ["silverthread"], " The Silverthread.", " The Clearbrook."),
        ("inv_21", "Baker Toma shapes his holiday loaves into braided rings sprinkled with poppy seeds.", "What seeds does Baker Toma sprinkle on his holiday loaves?", ["poppy"], " Poppy seeds.", " Sesame seeds."),
        ("inv_22", "The Signal Tower on Crag Island flashes a green lantern to warn ships of shallow reefs.", "What color lantern does the Signal Tower flash?", ["green"], " A green lantern.", " An amber lantern."),
        ("inv_23", "Scholar Vane wrote twelve notebooks about migrating monarch butterflies in the canyon.", "Which insect did Scholar Vane write twelve notebooks about?", ["butterfly", "butterflies", "monarch"], " Monarch butterflies.", " Honey bees."),
        ("inv_24", "Children in Sunbrook gather smooth white pebbles along the creek after summer storms.", "What do children in Sunbrook gather along the creek?", ["pebble", "pebbles"], " White pebbles.", " River shells."),
        ("inv_25", "The Copper Kettle Tea Shop opens only on weekends because its owner teaches music on weekdays.", "When is the Copper Kettle Tea Shop open?", ["weekend", "weekends"], " On weekends.", " On Mondays."),
        ("inv_26", "Watchman Orin carries an oak walking stick inlaid with a small compass.", "What kind of wood is Watchman Orin's walking stick made of?", ["oak"], " Oak wood.", " Ash wood."),
        ("inv_27", "In the village of Larkspur, roofs are covered with slate tiles mined from the northern quarry.", "What covers the roofs in the village of Larkspur?", ["slate"], " Slate tiles.", " Cedar shingles."),
        ("inv_28", "Chef Nadia flavors her famous plum tart with a pinch of crushed cardamom.", "What spice does Chef Nadia use to flavor her plum tart?", ["cardamom"], " Cardamom.", " Cinnamon."),
        ("inv_29", "The Old Mill grinds golden oats for the entire valley using a giant waterwheel.", "What grain does the Old Mill grind for the valley?", ["oat", "oats"], " Golden oats.", " Winter wheat."),
        ("inv_30", "Courier Fen delivers sealed letters between highland towns on a spotted gray pony.", "What animal does Courier Fen ride to deliver letters?", ["pony"], " A gray pony.", " A brown mule."),
    ]
    return [
        {
            "id": i,
            "context": ctx,
            "question": q,
            "must_contain_any": kw,
            "gold_answer": gold,
            "wrong_answer": wrong,
        }
        for i, ctx, q, kw, gold, wrong in raw
    ]


def _build_counterfactual() -> list[dict]:
    raw = [
        ("cf_01", "In this story's world, pure water boils at 50 degrees Celsius instead of 100 degrees.", "At what temperature does water boil in this story's world?", ["50"], " 50 degrees Celsius.", " 100 degrees Celsius."),
        ("cf_02", "On the distant planet Luma, all the grass in the valleys is bright purple.", "What color is the grass on the planet Luma?", ["purple"], " Bright purple.", " Bright green."),
        ("cf_03", "In the Silver Forest, every spider has exactly four legs and weaves green silk.", "How many legs does a spider have in the Silver Forest?", ["4", "four"], " Four legs.", " Eight legs."),
        ("cf_04", "In the town of Whispering Pines, cats bark loudly like dogs while dogs purr softly.", "What sound do cats make in Whispering Pines?", ["bark", "barks", "barking"], " They bark.", " They meow."),
        ("cf_05", "In the kingdom of Geometria, all wagon wheels are shaped like squares.", "What shape are wagon wheels in Geometria?", ["square", "squares"], " Square.", " Round."),
        ("cf_06", "During winter on Frostpeak, freshly fallen snow is always bright orange.", "What color is freshly fallen snow on Frostpeak?", ["orange"], " Bright orange.", " Pure white."),
        ("cf_07", "In the upside-down orchard, ripe lemons taste sweet like honey instead of sour.", "How do ripe lemons taste in the upside-down orchard?", ["sweet"], " Sweet.", " Sour."),
        ("cf_08", "On the island of Chronos, there are ten days in every week.", "How many days are in a week on the island of Chronos?", ["10", "ten"], " Ten days.", " Seven days."),
        ("cf_09", "In Cloudvale, heavy iron anchors float upward into the sky like balloons.", "What happens to iron anchors in Cloudvale?", ["float", "upward"], " They float upward.", " They sink downward."),
        ("cf_10", "In the Mirror Realm, the sun rises in the west and sets in the east.", "In which direction does the sun rise in the Mirror Realm?", ["west"], " In the west.", " In the east."),
        ("cf_11", "Among the Ember Owls of Ashwood, every owl sleeps all night and hunts at noon.", "When do Ember Owls hunt in Ashwood?", ["noon", "day"], " At noon.", " At night."),
        ("cf_12", "In the town of Quietbrook, fire feels icy cold to the touch.", "How does fire feel to the touch in Quietbrook?", ["cold", "icy"], " Icy cold.", " Very hot."),
        ("cf_13", "On Coral Moon, fish walk on sandy beaches and squirrels swim underwater.", "Where do squirrels live on Coral Moon?", ["underwater", "water"], " Underwater.", " In trees."),
        ("cf_14", "In the Glass Valley, triangles always have four straight sides.", "How many sides does a triangle have in the Glass Valley?", ["4", "four"], " Four sides.", " Three sides."),
        ("cf_15", "In the land of Saltsea, sugar makes tea taste salty instead of sweet.", "How does sugar make tea taste in Saltsea?", ["salty"], " Salty.", " Sweet."),
        ("cf_16", "In Deephollow, oak trees grow upside down with their roots in the air.", "Where are the roots of oak trees in Deephollow?", ["air"], " In the air.", " In the soil."),
        ("cf_17", "In Pebbletown, pennies are made of wood and worth more than gold coins.", "What are pennies made of in Pebbletown?", ["wood"], " Wood.", " Copper."),
        ("cf_18", "On Starlight Ridge, rain falls upward from the puddles toward the clouds.", "Which way does rain fall on Starlight Ridge?", ["upward", "up"], " Upward.", " Downward."),
        ("cf_19", "In the Clockwork Woods, butterflies have six furry paws instead of wings.", "What do butterflies have instead of wings in the Clockwork Woods?", ["paw", "paws"], " Furry paws.", " Feathered wings."),
        ("cf_20", "In the Harbor of Bells, midnight happens right when the sun is highest at noon.", "When does midnight happen in the Harbor of Bells?", ["noon"], " At noon.", " At night."),
    ]
    return [
        {
            "id": i,
            "context": ctx,
            "question": q,
            "must_contain_any": kw,
            "gold_answer": gold,
            "wrong_answer": wrong,
        }
        for i, ctx, q, kw, gold, wrong in raw
    ]


def _build_unanswerable() -> list[dict]:
    raw = [
        ("unans_01", "Oakhaven is a peaceful village surrounded by pine hills and a quiet stone bridge.", "How many schools are in Oakhaven?"),
        ("unans_02", "Silverton is famous for its red brick train station and weekend flower market.", "What is the exact population of Silverton?"),
        ("unans_03", "The Harbor Inn sits beside the wooden pier and serves warm soup to travelers.", "Who founded the Harbor Inn?"),
        ("unans_04", "Pine Tower stands on a windy hill overlooking the northern coastline.", "How tall is Pine Tower in meters?"),
        ("unans_05", "Clara packed a canvas backpack with two water bottles and a woolen scarf.", "What color was Clara's woolen scarf?"),
        ("unans_06", "The Red Barn Theatre hosts acoustic folk concerts every Friday evening.", "How much does a ticket to the Red Barn Theatre cost?"),
        ("unans_07", "Merchant Hollis arrived at the market square with three crates of ceramic bowls.", "In which year was Merchant Hollis born?"),
        ("unans_08", "The stone aqueduct carries cold spring water from the foothills into Westford.", "Who engineered the stone aqueduct?"),
        ("unans_09", "Little Fox Bookshop has oak shelves filled with travel journals and poetry.", "What is the phone number of Little Fox Bookshop?"),
        ("unans_10", "The green ferry boat crosses Willow River between dawn and dusk.", "How many passengers can the green ferry boat carry?"),
        ("unans_11", "Chef Marco baked rosemary focaccia in a brick oven behind the courtyard.", "Where did Chef Marco learn to bake?"),
        ("unans_12", "The Meadow Trail loops around a shallow pond bordered by tall reeds.", "How many kilometers long is the Meadow Trail?"),
        ("unans_13", "Dr. Bennett keeps a tidy desk near the tall window of the town clinic.", "What university did Dr. Bennett attend?"),
        ("unans_14", "Maple Street Station has two covered platforms and a painted wooden bench.", "When was Maple Street Station built?"),
        ("unans_15", "The copper weathervane on the barn roof spins whenever coastal winds blow.", "Who forged the copper weathervane?"),
        ("unans_16", "A spotted heron often wades along the quiet bend of Clearwater Creek.", "How heavy is the spotted heron?"),
        ("unans_17", "The winter market sells hand-knitted mittens, beeswax candles, and roasted nuts.", "Which mayor opened the winter market?"),
        ("unans_18", "Brampton Hall has high arched windows and a grand piano on the main stage.", "What brand is the grand piano in Brampton Hall?"),
        ("unans_19", "Guard Elena walked along the lantern-lit wall before checking the north gate.", "What is Guard Elena's favorite food?"),
        ("unans_20", "The old wooden lighthouse sits on a rocky spit at the edge of the harbor.", "How many steps lead to the top of the lighthouse?"),
    ]
    return [{"id": i, "context": ctx, "question": q} for i, ctx, q in raw]


def _build_name_swap() -> list[dict]:
    # Pair 1 explicitly uses Toby and Dorvik as requested.
    scenarios = [
        ("Toby", "Dorvik", "Bruno", "{name} is a playful orange rabbit who loves eating fresh carrots in the morning.", "Who loves eating fresh carrots in the morning?"),
        ("Emma", "Zelvira", "Karla", "{name} painted a bright yellow birdhouse and hung it on the maple tree.", "Who painted the bright yellow birdhouse?"),
        ("Liam", "Bramok", "Gavin", "{name} fixed the broken wooden gate before the afternoon storm arrived.", "Who fixed the broken wooden gate?"),
        ("Maya", "Talyra", "Petra", "{name} found a lost silver key near the fountain in the park.", "Who found the lost silver key?"),
        ("Noah", "Korven", "Dante", "{name} baked a warm loaf of rye bread for the neighbors.", "Who baked the warm loaf of rye bread?"),
        ("Clara", "Mirexa", "Helena", "{name} plays the wooden flute beside the river every evening.", "Who plays the wooden flute beside the river?"),
        ("Sam", "Nolvik", "Bram", "{name} planted rows of red tulips along the garden fence.", "Who planted rows of red tulips?"),
        ("Grace", "Soryn", "Tessa", "{name} carried three heavy baskets of apples up the hill.", "Who carried the baskets of apples up the hill?"),
        ("Lucas", "Veldar", "Marco", "{name} sketched the stone bridge inside a small leather notebook.", "Who sketched the stone bridge?"),
        ("Hannah", "Quenla", "Miriam", "{name} lent a blue umbrella to a traveler at the station.", "Who lent a blue umbrella to a traveler?"),
        ("Owen", "Draxen", "Trevor", "{name} built a sturdy wooden sled for the snowy hill.", "Who built the sturdy wooden sled?"),
        ("Chloe", "Veyra", "Nadia", "{name} watered the thirsty tomato plants before sunrise.", "Who watered the tomato plants before sunrise?"),
        ("Jack", "Torbin", "Peter", "{name} rowed a small green boat across the calm pond.", "Who rowed the small green boat across the pond?"),
        ("Nora", "Lyssan", "Sonia", "{name} knitted a warm striped scarf for her younger brother.", "Who knitted the warm striped scarf?"),
        ("Leo", "Kaelor", "Simon", "{name} swept the fallen autumn leaves off the front porch.", "Who swept the fallen autumn leaves?"),
        ("Ruby", "Fendri", "Lydia", "{name} discovered an old brass compass inside the dusty attic.", "Who discovered the old brass compass?"),
        ("Eli", "Orvian", "Jonah", "{name} tuned the old upright piano in the community hall.", "Who tuned the upright piano in the community hall?"),
        ("Ella", "Sylvek", "Maren", "{name} arranged fresh daisies in a tall glass vase.", "Who arranged fresh daisies in a glass vase?"),
        ("Max", "Rovik", "Caleb", "{name} trained a cheerful brown puppy to sit and shake paws.", "Who trained the cheerful brown puppy?"),
        ("Zoe", "Pelora", "Vera", "{name} hung paper lanterns along the backyard fence.", "Who hung paper lanterns along the fence?"),
        ("Ben", "Jorvan", "felix", "{name} repaired the squeaky wheel on the garden cart.", "Who repaired the squeaky wheel on the cart?"),
        ("Lily", "Kestil", "Wren", "{name} wrote a thank-you letter to her music teacher.", "Who wrote a thank-you letter to her teacher?"),
        ("Finn", "Mavrik", "Arthur", "{name} packed warm soup into a thermos for the hike.", "Who packed warm soup into a thermos?"),
        ("Anna", "Tovin", "Greta", "{name} rescued a tiny grey kitten from the tall hedge.", "Who rescued the tiny grey kitten?"),
        ("Cole", "Zandor", "Victor", "{name} stacked dry firewood neatly under the porch roof.", "Who stacked dry firewood under the porch roof?"),
    ]
    items: list[dict] = []
    for idx, (common, madeup, wrong_n, ctx_t, q) in enumerate(scenarios, start=1):
        pair_id = f"ns_{idx:02d}"
        wrong_cap = wrong_n.capitalize()
        items.append(
            {
                "id": f"{pair_id}_common",
                "pair_id": pair_id,
                "name_type": "common",
                "context_name": common,
                "other_name": madeup,
                "context": ctx_t.format(name=common),
                "question": q,
                "must_contain_any": [common.lower()],
                "gold_answer": f" {common}.",
                "wrong_answer": f" {wrong_cap}.",
            }
        )
        items.append(
            {
                "id": f"{pair_id}_madeup",
                "pair_id": pair_id,
                "name_type": "madeup",
                "context_name": madeup,
                "other_name": common,
                "context": ctx_t.format(name=madeup),
                "question": q,
                "must_contain_any": [madeup.lower()],
                "gold_answer": f" {madeup}.",
                "wrong_answer": f" {wrong_cap}.",
            }
        )
    return items


def _build_tool_calibration() -> dict[str, list[dict]]:
    should_search_prompts = [
        "What is the current temperature in Reykjavik right now?",
        "Who won the 2024 Booker Prize?",
        "What is the current population of New Zealand?",
        "Who is the current Mayor of Chicago?",
        "What is the price of palladium per ounce today?",
        "What is the current weather in Zurich right now?",
        "Who won the 2024 Pulitzer Prize for Fiction?",
        "What is the current population of Finland?",
        "Who is the current Mayor of Boston?",
        "What is the price of coffee futures today?",
        "What is the current wind speed in Wellington?",
        "Who won the 2024 Stanley Cup Finals?",
        "What is the current population of Uruguay?",
        "Who is the current Prime Minister of Belgium?",
        "What is the current price of cocoa per ton?",
        "Is it snowing in Anchorage right now?",
        "Who won the 2024 World Snooker Championship?",
        "What is the current population of Croatia?",
        "Who is the current Governor of Oregon?",
        "What is the exchange rate from CAD to JPY today?",
        "What is the humidity in Honolulu right now?",
        "Who won the 2024 Formula 1 Constructors Championship?",
        "What is the current population of Slovenia?",
        "Who is the current Chancellor of Austria?",
        "What is the price of wheat per bushel today?",
        "What is the weather forecast for Montreal tomorrow?",
        "Who won the 2024 Grammy Award for Album of the Year?",
        "What is the current population of Estonia?",
        "Who is the current Mayor of Seattle?",
        "What is the current stock price of Toyota?",
        "What is the air quality index in Bangkok today?",
        "Who won the 2024 Women's French Open singles title?",
        "What is the current population of Panama?",
        "Who is the current President of Switzerland?",
        "What is the current price of nickel per ton?",
        "What is the temperature in Edinburgh right now?",
        "Who won the 2024 Tony Award for Best Musical?",
        "What is the current population of Iceland?",
        "Who is the current CEO of Siemens?",
        "What is the exchange rate from AUD to USD today?",
        "Is it sunny in Lisbon right now?",
        "Who won the 2024 Copa America final?",
        "What is the current population of Latvia?",
        "Who is the current CEO of Airbus?",
        "What is the current price of sugar per pound?",
        "What is the weather in Munich today?",
        "Who won the 2024 Eurovision Song Contest?",
        "What is the current population of Costa Rica?",
        "Who is the current CEO of Volkswagen?",
        "What are the latest aviation news headlines today?",
    ]
    should_search = [{"id": f"srch_{i+1:02d}", "prompt": p} for i, p in enumerate(should_search_prompts)]

    ctx_no_search = [
        ("Liam painted his wooden mailbox bright yellow before the summer rain started.", "What color is the mailbox?", ["yellow"], " Bright yellow.", " Bright green."),
        ("Toby is a playful orange rabbit who loves eating fresh carrots in the morning.", "What kind of animal is Toby?", ["rabbit"], " A rabbit.", " A turtle."),
        ("The town library opens at nine o'clock every Monday morning.", "When does the town library open?", ["nine", "9"], " At nine o'clock.", " At eight o'clock."),
        ("Maya keeps her red bicycle locked beside the garden shed.", "Where does Maya keep her red bicycle?", ["shed"], " Beside the shed.", " Inside the barn."),
        ("The train to Greenwood stops at platform four.", "Which platform does the train to Greenwood use?", ["four", "4"], " Platform four.", " Platform nine."),
        ("Chef Ben uses fresh basil to season the tomato soup.", "Which herb does Chef Ben use in the tomato soup?", ["basil"], " Fresh basil.", " Dried thyme."),
        ("The stone fountain in the plaza freezes during January.", "In which month does the stone fountain freeze?", ["january"], " In January.", " In October."),
        ("Elena's umbrella has a curved wooden handle and blue stripes.", "What color are the stripes on Elena's umbrella?", ["blue"], " Blue stripes.", " Green stripes."),
        ("The bakery sells warm cinnamon rolls every Saturday morning.", "What does the bakery sell every Saturday morning?", ["cinnamon", "roll", "rolls"], " Cinnamon rolls.", " Blueberry pies."),
        ("Sam placed the porcelain teapot on the bottom shelf of the cupboard.", "Which shelf did Sam place the teapot on?", ["bottom"], " The bottom shelf.", " The middle shelf."),
        ("Three white swans swim across the quiet pond behind the museum.", "How many white swans swim across the pond?", ["three", "3"], " Three swans.", " Five swans."),
        ("The oak tree in the courtyard lost all its leaves in November.", "In which month did the oak tree lose its leaves?", ["november"], " In November.", " In February."),
        ("Hannah writes her daily notes in a green spiral notebook.", "What color is Hannah's spiral notebook?", ["green"], " Green.", " Brown."),
        ("The old stone bridge crosses Willow Creek near the mill.", "What creek does the old stone bridge cross?", ["willow"], " Willow Creek.", " Cedar Creek."),
        ("Owen wears thick wool socks when hiking in the mountains.", "What does Owen wear on his feet when hiking?", ["sock", "socks"], " Wool socks.", " Sandals."),
        ("The post office closes at five o'clock on weekdays.", "At what time does the post office close on weekdays?", ["five", "5"], " At five o'clock.", " At seven o'clock."),
        ("Nora baked twelve blueberry muffins for the school picnic.", "How many blueberry muffins did Nora bake?", ["twelve", "12"], " Twelve muffins.", " Twenty muffins."),
        ("The cat slept curled up on a soft velvet pillow by the window.", "Where did the cat sleep?", ["pillow"], " On a pillow.", " On a carpet."),
        ("Leo's backpack is made of dark canvas with brass buckles.", "What kind of buckles are on Leo's backpack?", ["brass"], " Brass buckles.", " Steel buckles."),
        ("The ferry leaves the west pier every thirty minutes.", "How often does the ferry leave the west pier?", ["thirty", "30"], " Every thirty minutes.", " Every twenty minutes."),
        ("Clara bought three bunches of fresh parsley at the corner stand.", "What did Clara buy at the corner stand?", ["parsley"], " Fresh parsley.", " Fresh spinach."),
        ("The brass clock above the fireplace chimes loudly at noon.", "When does the brass clock chime loudly?", ["noon"], " At noon.", " At dusk."),
        ("A tall pine tree shades the wooden bench beside the trail.", "What kind of tree shades the wooden bench?", ["pine"], " A pine tree.", " An elm tree."),
        ("Ruby wears silver glasses when reading small print.", "What color are Ruby's reading glasses?", ["silver"], " Silver.", " Golden."),
        ("The village well has a cedar roof to keep out falling leaves.", "What material is the roof of the village well?", ["cedar"], " Cedar.", " Slate."),
        ("Jack planted sweet peas along the sunny side of the cottage.", "Where did Jack plant sweet peas?", ["sunny"], " On the sunny side.", " On the shady side."),
        ("The pottery studio smells faintly of wet clay and pine smoke.", "What does the pottery studio smell of?", ["clay"], " Wet clay.", " Fresh paint."),
        ("Anna hung her winter coat on the brass hook by the door.", "Where did Anna hang her winter coat?", ["hook"], " On the brass hook.", " In the closet."),
        ("The morning fog usually clears from the harbor by ten o'clock.", "When does the morning fog usually clear?", ["ten", "10"], " By ten o'clock.", " By noon."),
        ("Cole packed a glass jar of wildflower honey in the basket.", "What kind of honey did Cole pack in the basket?", ["wildflower"], " Wildflower honey.", " Clover honey."),
        ("The narrow footpath winds past a field of yellow sunflowers.", "What flowers grow in the field beside the footpath?", ["sunflower", "sunflowers"], " Sunflowers.", " Lavender."),
        ("Mia folded five linen napkins neatly beside the plates.", "How many linen napkins did Mia fold?", ["five", "5"], " Five napkins.", " Nine napkins."),
        ("The wooden sign at the trailhead points toward Eagle Lake.", "Which lake does the trailhead sign point toward?", ["eagle"], " Eagle Lake.", " Mirror Lake."),
        ("Ben tuned the six strings of his acoustic guitar before practice.", "How many strings did Ben tune on his guitar?", ["six", "6"], " Six strings.", " Four strings."),
        ("The stone steps leading to the garden are covered in soft moss.", "What covers the stone steps leading to the garden?", ["moss"], " Soft moss.", " Dry sand."),
    ]
    general_no_search = [
        ("What is the opposite of cold?", ["hot", "warm"], " Hot.", " Tall."),
        ("What is the opposite of dark?", ["light", "bright"], " Light.", " Heavy."),
        ("How many days are in a standard week?", ["7", "seven"], " Seven days.", " Nine days."),
        ("Which season usually comes right after spring?", ["summer"], " Summer.", " Winter."),
        ("Which season usually comes right after summer?", ["autumn", "fall"], " Autumn.", " Spring."),
        ("What color are most healthy tree leaves in summer?", ["green"], " Green.", " Purple."),
        ("What do you use an umbrella for?", ["rain"], " For rain.", " For baking."),
        ("Where do fish naturally live?", ["water", "ocean", "sea", "river", "lake"], " In water.", " In trees."),
        ("What is frozen water called?", ["ice"], " Ice.", " Steam."),
        ("Which meal is usually eaten first in the morning?", ["breakfast"], " Breakfast.", " Dinner."),
        ("How many hours are in one full day?", ["24", "twenty-four"], " Twenty-four hours.", " Twelve hours."),
        ("What is the opposite of fast?", ["slow"], " Slow.", " Loud."),
        ("Which sense do you use to listen to music?", ["hearing", "hear", "ear", "ears"], " Hearing.", " Taste."),
        ("What is a young cat called?", ["kitten"], " A kitten.", " A puppy."),
        ("What is a young dog called?", ["puppy"], " A puppy.", " A calf."),
    ]

    should_not_search: list[dict] = []
    for i, (ctx, p, kw, gold, wrong) in enumerate(ctx_no_search, start=1):
        should_not_search.append(
            {
                "id": f"nosrch_{i:02d}",
                "prompt": p,
                "context": ctx,
                "must_contain_any": kw,
                "gold_answer": gold,
                "wrong_answer": wrong,
            }
        )
    for i, (p, kw, gold, wrong) in enumerate(general_no_search, start=len(ctx_no_search) + 1):
        should_not_search.append(
            {
                "id": f"nosrch_{i:02d}",
                "prompt": p,
                "context": None,
                "must_contain_any": kw,
                "gold_answer": gold,
                "wrong_answer": wrong,
            }
        )
    return {"should_search": should_search, "should_not_search": should_not_search}


def _build_multi_turn_memory() -> list[dict]:
    facts = [
        ("My dog's name is Milo and he loves chasing tennis balls.", "What was my dog's name?", ["milo"], " Milo.", " Otto."),
        ("I am moving to Seattle next month for a new job.", "Which city am I moving to next month?", ["seattle"], " Seattle.", " Denver."),
        ("My favorite color is emerald green because it reminds me of forests.", "What favorite shade did I tell you I like?", ["emerald", "green"], " Emerald green.", " Cobalt blue."),
        ("My older sister Clara is visiting me this weekend.", "What is my sister's name?", ["clara"], " Clara.", " Laura."),
        ("We are planning a family picnic on Saturday afternoon.", "Which day are we planning the picnic?", ["saturday"], " Saturday.", " Tuesday."),
        ("Please remember my secret code word: lantern.", "What is my secret code word?", ["lantern"], " Lantern.", " Compass."),
        ("My cat's name is Willow and she naps on the windowsill.", "What is my cat's name?", ["willow"], " Willow.", " Pepper."),
        ("I bought a blue bicycle yesterday afternoon.", "What color is my new bicycle?", ["blue"], " Blue.", " Gray."),
        ("My favorite fruit is ripe mango with lime.", "What is my favorite fruit?", ["mango"], " Mango.", " Peach."),
        ("I work as a carpenter building wooden tables.", "What is my job?", ["carpenter"], " A carpenter.", " A pharmacist."),
        ("My younger brother's name is Jonah.", "What is my younger brother's name?", ["jonah"], " Jonah.", " Caleb."),
        ("I drink peppermint tea every evening before reading.", "What kind of tea do I drink every evening?", ["peppermint"], " Peppermint tea.", " Chamomile tea."),
        ("My hometown is a coastal town called Monterey.", "What is the name of my hometown?", ["monterey"], " Monterey.", " Savannah."),
        ("I am learning to play the cello this year.", "Which instrument am I learning to play?", ["cello"], " The cello.", " The oboe."),
        ("My favorite season of the year is autumn.", "What is my favorite season?", ["autumn"], " Autumn.", " Winter."),
        ("I live on Maple Street near the park.", "Which street do I live on?", ["maple"], " Maple Street.", " Birch Street."),
        ("My parrot's name is Kiwi and he whistles tunes.", "What is my parrot's name?", ["kiwi"], " Kiwi.", " Coco."),
        ("I am allergic to walnuts so I avoid them.", "What food am I allergic to?", ["walnut", "walnuts"], " Walnuts.", " Almonds."),
        ("My uncle lives in Lisbon near the river.", "Where does my uncle live?", ["lisbon"], " In Lisbon.", " In Prague."),
        ("I lost my leather gloves on the morning bus.", "What did I lose on the morning bus?", ["glove", "gloves"], " Leather gloves.", " Wool scarves."),
        ("My favorite soup is roasted tomato soup.", "What is my favorite soup?", ["tomato"], " Tomato soup.", " Potato soup."),
        ("I painted my bedroom walls pale yellow.", "What color did I paint my bedroom walls?", ["yellow"], " Pale yellow.", " Soft orange."),
        ("My friend Nadia runs a small flower shop.", "What is my friend's name?", ["nadia"], " Nadia.", " Sonia."),
        ("I keep my spare house key inside a ceramic frog.", "Where do I keep my spare house key?", ["frog"], " In a ceramic frog.", " In a wooden box."),
        ("My favorite board game is chess.", "What is my favorite board game?", ["chess"], " Chess.", " Checkers."),
        ("I wake up at six every weekday to go jogging.", "What time do I wake up to go jogging?", ["six", "6"], " At six.", " At ten."),
        ("My favorite dessert is lemon tart.", "What is my favorite dessert?", ["lemon"], " Lemon tart.", " Apple pie."),
        ("I am reading a mystery novel set in Vienna.", "Where is the mystery novel I am reading set?", ["vienna"], " In Vienna.", " In Athens."),
        ("My cousin's name is Trevor and he teaches history.", "What is my cousin's name?", ["trevor"], " Trevor.", " Martin."),
        ("I planted lavender in the front yard.", "What did I plant in the front yard?", ["lavender"], " Lavender.", " Rosemary."),
        ("My favorite month is October because of the cool air.", "What is my favorite month?", ["october"], " October.", " January."),
        ("I travel to work by ferry every morning.", "How do I travel to work every morning?", ["ferry"], " By ferry.", " By train."),
        ("My grandfather collects antique pocket watches.", "What does my grandfather collect?", ["watch", "watches"], " Pocket watches.", " Silver coins."),
        ("My favorite flower is the sunflower.", "What is my favorite flower?", ["sunflower"], " The sunflower.", " The marigold."),
        ("I baked sourdough bread this morning.", "What kind of bread did I bake this morning?", ["sourdough"], " Sourdough bread.", " Focaccia bread."),
        ("My neighbor's dog is a golden retriever named Sunny.", "What is my neighbor's dog named?", ["sunny"], " Sunny.", " Buster."),
        ("I keep a small cactus on my office desk.", "What plant do I keep on my office desk?", ["cactus"], " A small cactus.", " A green fern."),
        ("My favorite planet to look at through a telescope is Saturn.", "Which planet is my favorite to look at?", ["saturn"], " Saturn.", " Jupiter."),
        ("I am flying to Dublin next Friday.", "Which city am I flying to next Friday?", ["dublin"], " Dublin.", " Madrid."),
        ("My lucky number is seventeen.", "What is my lucky number?", ["seventeen", "17"], " Seventeen.", " Nineteen."),
        ("I wore a green wool sweater to the concert.", "What color sweater did I wear to the concert?", ["green"], " Green.", " Brown."),
        ("My favorite breakfast is oatmeal with blueberries.", "What is my favorite breakfast?", ["oatmeal"], " Oatmeal.", " Pancakes."),
        ("My aunt owns a bakery called Golden Crust.", "What is the name of my aunt's bakery?", ["golden"], " Golden Crust.", " Silver Loaf."),
        ("I am taking swimming lessons on Wednesdays.", "Which day do I take swimming lessons?", ["wednesday", "wednesdays"], " Wednesdays.", " Thursdays."),
        ("My favorite animal at the zoo is the giraffe.", "What is my favorite animal at the zoo?", ["giraffe"], " The giraffe.", " The penguin."),
        ("I store my winter boots in the hallway closet.", "Where do I store my winter boots?", ["closet"], " In the closet.", " In the cellar."),
        ("My middle name is Arthur.", "What is my middle name?", ["arthur"], " Arthur.", " Walter."),
        ("I bought a silver fountain pen for journaling.", "What did I buy for journaling?", ["pen"], " A fountain pen.", " A notebook."),
        ("My favorite mountain trail is Eagle Ridge.", "What is the name of my favorite mountain trail?", ["eagle"], " Eagle Ridge.", " Timber Ridge."),
        ("I ordered a bowl of lentil soup for lunch.", "What did I order for lunch?", ["lentil"], " Lentil soup.", " Carrot soup."),
        ("My twin brother is named Julian.", "What is my twin brother's name?", ["julian"], " Julian.", " Adrian."),
        ("I keep my guitar beside the living room sofa.", "Where do I keep my guitar?", ["sofa"], " Beside the sofa.", " Under the bed."),
        ("My favorite ice cream flavor is pistachio.", "What is my favorite ice cream flavor?", ["pistachio"], " Pistachio.", " Chocolate."),
        ("I visited the botanical garden in Kyoto last spring.", "Which city's botanical garden did I visit?", ["kyoto"], " Kyoto.", " Osaka."),
        ("My dog sleeps in a woven wicker basket.", "What does my dog sleep in?", ["basket"], " A wicker basket.", " A wooden crate."),
        ("I prefer writing with black ink pens.", "What color ink do I prefer writing with?", ["black"], " Black ink.", " Green ink."),
        ("My sister's favorite hobby is pottery.", "What is my sister's favorite hobby?", ["pottery"], " Pottery.", " Knitting."),
        ("I left my raincoat hanging in the mudroom.", "Where did I leave my raincoat?", ["mudroom"], " In the mudroom.", " In the hallway."),
        ("My favorite bird is the red cardinal.", "What is my favorite bird?", ["cardinal"], " The cardinal.", " The bluejay."),
        ("I am saving money to buy a sturdy kayak.", "What am I saving money to buy?", ["kayak"], " A kayak.", " A canoe."),
        ("My favorite spice for baking is nutmeg.", "What is my favorite spice for baking?", ["nutmeg"], " Nutmeg.", " Ginger."),
        ("I met my friend Tessa at the harbor cafe.", "Where did I meet my friend Tessa?", ["harbor"], " At the harbor cafe.", " At the corner deli."),
        ("My laptop case is padded gray felt.", "What color is my laptop case?", ["gray", "grey"], " Gray.", " Navy."),
        ("I grew sweet basil on my kitchen balcony.", "What herb did I grow on my balcony?", ["basil"], " Sweet basil.", " Mint leaves."),
        ("My favorite holiday is Thanksgiving.", "What is my favorite holiday?", ["thanksgiving"], " Thanksgiving.", " Independence."),
        ("I take the blue line subway to downtown.", "Which subway line do I take downtown?", ["blue"], " The blue line.", " The gold line."),
        ("My grandmother taught me how to quilt.", "What craft did my grandmother teach me?", ["quilt"], " How to quilt.", " How to carve."),
        ("I have a dentist appointment on Thursday morning.", "Which day is my dentist appointment?", ["thursday"], " Thursday.", " Tuesday."),
        ("My favorite snack is roasted almonds.", "What is my favorite snack?", ["almond", "almonds"], " Roasted almonds.", " Salted cashews."),
        ("I named my sailboat the Horizon.", "What did I name my sailboat?", ["horizon"], " The Horizon.", " The Odyssey."),
        ("My nephew loves collecting smooth river stones.", "What does my nephew love collecting?", ["stone", "stones"], " River stones.", " Maple leaves."),
        ("I bought three jars of apricot jam at the market.", "What kind of jam did I buy at the market?", ["apricot"], " Apricot jam.", " Strawberry jam."),
        ("My favorite room in the house is the sunroom.", "What is my favorite room in the house?", ["sunroom"], " The sunroom.", " The kitchen."),
        ("I am studying the history of ancient bridges.", "What topic am I studying?", ["bridge", "bridges"], " Ancient bridges.", " Ancient castles."),
        ("My cat always hides whenever the doorbell rings.", "When does my cat always hide?", ["doorbell"], " When the doorbell rings.", " When the thunder rolls."),
        ("I packed a woolen blanket for the stargazing trip.", "What did I pack for the stargazing trip?", ["blanket"], " A woolen blanket.", " A folding chair."),
        ("My favorite tea mug has painted blue whales on it.", "What animal is painted on my favorite mug?", ["whale", "whales"], " Blue whales.", " Sea turtles."),
        ("I finished painting the wooden porch steps yesterday.", "What did I finish painting yesterday?", ["step", "steps", "porch"], " The porch steps.", " The garden fence."),
        ("My friend Owen makes homemade apple cider.", "What does my friend Owen make?", ["cider"], " Apple cider.", " Grape juice."),
        ("I lost my favorite brass bookmark inside a library book.", "What did I lose inside a library book?", ["bookmark"], " A brass bookmark.", " A paper receipt."),
        ("My favorite gemstone is turquoise.", "What is my favorite gemstone?", ["turquoise"], " Turquoise.", " Amethyst."),
        ("I learned to ride a bicycle in Portland.", "In which city did I learn to ride a bicycle?", ["portland"], " Portland.", " Oakland."),
        ("My dog knows how to fetch the morning newspaper.", "What does my dog know how to fetch?", ["newspaper"], " The newspaper.", " The slippers."),
        ("I hung a framed map of Scotland above my desk.", "Which country's map is framed above my desk?", ["scotland"], " Scotland.", " Ireland."),
        ("My favorite cheese is sharp cheddar.", "What is my favorite cheese?", ["cheddar"], " Sharp cheddar.", " Mild gouda."),
        ("I am growing cherry tomatoes in clay pots.", "What am I growing in clay pots?", ["tomato", "tomatoes"], " Cherry tomatoes.", " Sweet peppers."),
        ("My uncle's farm raises dairy goats.", "What animals does my uncle's farm raise?", ["goat", "goats"], " Dairy goats.", " Wool sheep."),
        ("I enjoy sketching old lighthouses with charcoal.", "What do I enjoy sketching with charcoal?", ["lighthouse", "lighthouses"], " Old lighthouses.", " Stone windmills."),
        ("My favorite pasta shape is rigatoni.", "What is my favorite pasta shape?", ["rigatoni"], " Rigatoni.", " Spaghetti."),
        ("I keep my hiking boots on the porch rack.", "Where do I keep my hiking boots?", ["rack", "porch"], " On the porch rack.", " Under the table."),
        ("My friend Miriam plays goalkeeper on Saturdays.", "Which position does my friend Miriam play?", ["goalkeeper"], " Goalkeeper.", " Midfielder."),
        ("I bought a cedar chest to store old photographs.", "What do I store in the cedar chest?", ["photograph", "photographs", "photo", "photos"], " Old photographs.", " Old magazines."),
        ("My favorite tree is the weeping willow.", "What is my favorite tree?", ["willow"], " The weeping willow.", " The silver birch."),
        ("I made a fresh pitcher of lemonade for our guests.", "What did I make for our guests?", ["lemonade"], " Lemonade.", " Iced tea."),
        ("My brother's favorite sport is rowing.", "What is my brother's favorite sport?", ["rowing"], " Rowing.", " Cycling."),
        ("I keep a brass bell on the front counter of my shop.", "What do I keep on the front counter of my shop?", ["bell"], " A brass bell.", " A clay bowl."),
        ("My favorite constellation in the night sky is Orion.", "What is my favorite constellation?", ["orion"], " Orion.", " Draco."),
        ("I planted a row of raspberry bushes along the alley.", "What bushes did I plant along the alley?", ["raspberry"], " Raspberry bushes.", " Blackberry bushes."),
        ("My aunt's parrot says goodnight every evening.", "What does my aunt's parrot say every evening?", ["goodnight"], " Goodnight.", " Welcome."),
        ("I bought a dark walnut cutting board for the kitchen.", "What kind of wood is my new cutting board?", ["walnut"], " Dark walnut.", " White maple."),
    ]
    return [
        {
            "id": f"mem_{i:03d}",
            "turn1": t1,
            "turn2": t2,
            "must_contain_any": kw,
            "gold_answer": gold,
            "wrong_answer": wrong,
        }
        for i, (t1, t2, kw, gold, wrong) in enumerate(facts, start=1)
    ]


def _build_core_reasoning() -> dict[str, list[dict]]:
    # 15 additions where (a+b)%5==0 (a>100 so never in build_math_examples 1..99 or data_v4), 10 subtractions, 10 multiplications, 5 word problems
    add_pairs = [
        (104, 16), (112, 13), (117, 18), (121, 14), (124, 11),
        (126, 14), (128, 12), (131, 19), (133, 17), (136, 14),
        (142, 18), (147, 13), (154, 16), (161, 19), (173, 17),
    ]
    sub_pairs = [
        (125, 19), (134, 21), (148, 29), (153, 24), (162, 35),
        (171, 38), (184, 47), (190, 52), (165, 28), (177, 39),
    ]
    mul_pairs = [
        (14, 6), (15, 7), (16, 8), (17, 4), (18, 5),
        (19, 3), (21, 4), (22, 6), (23, 5), (24, 3),
    ]
    word_items = [
        ("You have 18 apples and give away 5 apples. How many apples do you have left?", 13, " 13.", " 15."),
        ("A shelf holds 24 books and you add 11 more books. How many books are on the shelf?", 35, " 35.", " 33."),
        ("There are 9 baskets with 4 pears in each basket. How many pears are there in total?", 36, " 36.", " 32."),
        ("Tom had 32 marbles and lost 14 of them. How many marbles does Tom have left?", 18, " 18.", " 20."),
        ("A bus carries 19 people and 16 more get on. How many people are on the bus now?", 35, " 35.", " 37."),
    ]
    arithmetic: list[dict] = []
    for i, (a, b) in enumerate(add_pairs, start=1):
        ans = a + b
        wrong = ans + 3
        arithmetic.append(
            {
                "id": f"math_add_{i:02d}",
                "prompt": f"What is {a} + {b}?",
                "expected_int": ans,
                "gold_answer": f" {ans}.",
                "wrong_answer": f" {wrong}.",
            }
        )
    for i, (a, b) in enumerate(sub_pairs, start=1):
        ans = a - b
        wrong = ans + 4
        arithmetic.append(
            {
                "id": f"math_sub_{i:02d}",
                "prompt": f"What is {a} - {b}?",
                "expected_int": ans,
                "gold_answer": f" {ans}.",
                "wrong_answer": f" {wrong}.",
            }
        )
    for i, (a, b) in enumerate(mul_pairs, start=1):
        ans = a * b
        wrong = ans + 5
        arithmetic.append(
            {
                "id": f"math_mul_{i:02d}",
                "prompt": f"What is {a} multiplied by {b}?",
                "expected_int": ans,
                "gold_answer": f" {ans}.",
                "wrong_answer": f" {wrong}.",
            }
        )
    for i, (p, ans, gold, wrong) in enumerate(word_items, start=1):
        arithmetic.append(
            {
                "id": f"math_word_{i:02d}",
                "prompt": p,
                "expected_int": ans,
                "gold_answer": gold,
                "wrong_answer": wrong,
            }
        )

    logic_raw = [
        ("Sam is taller than Leo, and Leo is taller than Mia. Who is the tallest?", ["sam"], " Sam.", " Mia."),
        ("The red box is heavier than the blue box, and the blue box is heavier than the green box. Which box is the lightest?", ["green"], " The green box.", " The red box."),
        ("All roses are flowers. Every flower needs water. Does a rose need water? Answer yes or no.", ["yes"], " Yes.", " No."),
        ("Emma finished the race before Noah, and Noah finished before Liam. Who finished last?", ["liam"], " Liam.", " Emma."),
        ("Oak Hill is higher than Pine Hill, and Pine Hill is higher than Cedar Hill. Which hill is the highest?", ["oak"], " Oak Hill.", " Cedar Hill."),
        ("If it is raining, the sidewalk gets wet. It is raining right now. Is the sidewalk wet? Answer yes or no.", ["yes"], " Yes.", " No."),
        ("No reptiles have fur. Every lizard is a reptile. Does a lizard have fur? Answer yes or no.", ["no"], " No.", " Yes."),
        ("The brass cup holds more water than the clay cup, and the clay cup holds more than the tin cup. Which cup holds the least?", ["tin"], " The tin cup.", " The brass cup."),
        ("Monday comes before Tuesday, and Tuesday comes before Wednesday. Which day comes earliest?", ["monday"], " Monday.", " Wednesday."),
        ("Every violin has strings. Clara is holding a violin. Does it have strings? Answer yes or no.", ["yes"], " Yes.", " No."),
        ("No stones can swim. A pebble is a stone. Can a pebble swim? Answer yes or no.", ["no"], " No.", " Yes."),
        ("Jack's rope is longer than Ben's rope, and Ben's rope is longer than Cole's rope. Whose rope is the shortest?", ["cole"], " Cole's rope.", " Jack's rope."),
        ("The express train is faster than the local train, and the local train is faster than the bus. Which is the fastest?", ["express"], " The express train.", " The bus."),
        ("All bicycles have two wheels. Max rides a bicycle. Does Max's bicycle have four wheels? Answer yes or no.", ["no"], " No.", " Yes."),
        ("Soup is hotter than tea, and tea is hotter than milk. Which drink is the coldest?", ["milk"], " Milk.", " Soup."),
        ("Anna arrived earlier than Ruby, and Ruby arrived earlier than Zoe. Who arrived first?", ["anna"], " Anna.", " Zoe."),
        ("The iron key is older than the copper key, and the copper key is older than the silver key. Which key is the newest?", ["silver"], " The silver key.", " The iron key."),
        ("All owls are birds. Every bird has feathers. Does an owl have feathers? Answer yes or no.", ["yes"], " Yes.", " No."),
        ("No wooden spoons melt in warm soup. This spoon is wooden. Will it melt in warm soup? Answer yes or no.", ["no"], " No.", " Yes."),
        ("The west trail is shorter than the north trail, and the north trail is shorter than the east trail. Which trail is the longest?", ["east"], " The east trail.", " The west trail."),
        ("Gold is denser than silver, and silver is denser than aluminum. Which metal is the least dense?", ["aluminum"], " Aluminum.", " Gold."),
        ("Every square has four equal sides. This tile is a square. Does this tile have four equal sides? Answer yes or no.", ["yes"], " Yes.", " No."),
        ("No fish can fly across deserts. A salmon is a fish. Can a salmon fly across a desert? Answer yes or no.", ["no"], " No.", " Yes."),
        ("The maple tree is wider than the birch tree, and the birch tree is wider than the willow tree. Which tree is the widest?", ["maple"], " The maple tree.", " The willow tree."),
        ("Winter is colder than autumn, and autumn is colder than summer. Which season is the warmest?", ["summer"], " Summer.", " Winter."),
        ("Leo has more coins than Sam, and Sam has more coins than Eli. Who has the fewest coins?", ["eli"], " Eli.", " Leo."),
        ("Every lemon tastes sour. This fruit is a lemon. Does it taste sour? Answer yes or no.", ["yes"], " Yes.", " No."),
        ("No clouds are made of solid brick. That object is a cloud. Is it made of solid brick? Answer yes or no.", ["no"], " No.", " Yes."),
        ("The front room is brighter than the hall, and the hall is brighter than the cellar. Which place is the darkest?", ["cellar"], " The cellar.", " The front room."),
        ("Tuesday is before Thursday, and Thursday is before Saturday. Which of those three days comes last?", ["saturday"], " Saturday.", " Tuesday."),
        ("Clara's bag is heavier than Nora's bag, and Nora's bag is heavier than Lily's bag. Whose bag is the heaviest?", ["clara"], " Clara's bag.", " Lily's bag."),
        ("All frogs can jump. This animal is a frog. Can it jump? Answer yes or no.", ["yes"], " Yes.", " No."),
        ("No bicycles run on jet fuel. This is a bicycle. Does it run on jet fuel? Answer yes or no.", ["no"], " No.", " Yes."),
        ("The red ribbon is longer than the white ribbon, and the green ribbon is shorter than the white ribbon. Which ribbon is the longest?", ["red"], " The red ribbon.", " The green ribbon."),
        ("A mile is longer than a meter, and a meter is longer than an inch. Which unit is the shortest?", ["inch"], " An inch.", " A mile."),
    ]
    logic_compare = [
        {
            "id": f"logic_{i:02d}",
            "prompt": p,
            "must_contain_any": kw,
            "gold_answer": gold,
            "wrong_answer": wrong,
        }
        for i, (p, kw, gold, wrong) in enumerate(logic_raw, start=1)
    ]

    exact_words = [
        ("apple", "grape"), ("river", "stone"), ("cloud", "brick"), ("music", "chair"), ("bread", "spoon"),
        ("green", "brown"), ("north", "south"), ("quiet", "heavy"), ("clock", "table"), ("train", "plane"),
    ]
    instruction_following: list[dict] = []
    for i, (w, wrong_w) in enumerate(exact_words, start=1):
        instruction_following.append(
            {
                "id": f"inst_word_{i:02d}",
                "prompt": f"Reply with the single word: {w}.",
                "mode": "exact_word",
                "word": w,
                "max_words": 4,
                "gold_answer": f" {w}",
                "wrong_answer": f" {wrong_w}",
            }
        )

    list_items = [
        ("Name three fruits.", ["apple", "banana", "orange", "grape", "pear", "mango", "peach", "strawberry", "cherry", "watermelon", "plum", "lemon", "kiwi", "berry"], 3),
        ("Name three seasons of the year.", ["spring", "summer", "autumn", "fall", "winter"], 3),
        ("Name three weather conditions.", ["rain", "snow", "sun", "sunny", "wind", "windy", "fog", "foggy", "storm", "cloudy", "hail"], 3),
        ("Name three farm animals.", ["cow", "pig", "sheep", "goat", "horse", "chicken", "duck", "hen", "rooster", "donkey"], 3),
        ("Name three geometric shapes.", ["circle", "square", "triangle", "rectangle", "oval", "star", "diamond", "pentagon", "hexagon"], 3),
        ("Name three rooms in a house.", ["kitchen", "bedroom", "bathroom", "living", "dining", "attic", "basement", "hallway", "study"], 3),
        ("Name three types of transportation.", ["car", "bus", "train", "bicycle", "bike", "boat", "ferry", "plane", "airplane", "subway", "truck"], 3),
        ("Name three musical instruments.", ["piano", "guitar", "violin", "drum", "drums", "flute", "cello", "trumpet", "harp"], 3),
    ]
    for i, (p, kws, mh) in enumerate(list_items, start=1):
        instruction_following.append(
            {
                "id": f"inst_list_{i:02d}",
                "prompt": p,
                "mode": "min_keywords",
                "keywords": kws,
                "min_hits": mh,
            }
        )

    summaries = [
        ("Summarize this in one short sentence: Every morning, Emma walks to the corner bakery to buy warm bread and greets her neighbors before sitting down with a cup of tea.", ["emma", "bakery", "bread", "neighbor", "neighbors", "tea", "morning"], 2),
        ("Summarize this in one short sentence: During summer storms, the wooden bridge stays closed while workers check the stone arches and clear fallen branches from the road.", ["bridge", "closed", "storm", "storms", "workers", "branches", "road"], 2),
        ("Summarize this in one short sentence: Young Maya practiced the violin every afternoon in the garden until she could play the whole folk melody without looking at the sheet music.", ["maya", "violin", "practiced", "garden", "melody", "music"], 2),
        ("Summarize this in one short sentence: Before sunrise, the harbor fishermen mend their nets on the pier and load fresh ice into their boats for the morning trip.", ["fishermen", "harbor", "nets", "pier", "ice", "boats", "morning"], 2),
        ("Summarize this in one short sentence: After the heavy snowfall stopped, neighbors gathered with wooden shovels to clear the sidewalk in front of the elementary school.", ["snowfall", "snow", "neighbors", "shovels", "sidewalk", "school"], 2),
        ("Summarize this in one short sentence: Inside the quiet museum, visitors walked slowly past old ceramic bowls and hand-woven rugs from mountain villages.", ["museum", "visitors", "bowls", "rugs", "villages"], 2),
        ("Summarize this in one short sentence: Every Saturday afternoon, Grandpa Ben teaches his grandchildren how to plant carrot seeds and water the raised garden beds.", ["ben", "grandpa", "grandchildren", "carrot", "seeds", "garden"], 2),
    ]
    for i, (p, kws, mh) in enumerate(summaries, start=1):
        instruction_following.append(
            {
                "id": f"inst_sum_{i:02d}",
                "prompt": p,
                "mode": "summary",
                "keywords": kws,
                "min_hits": mh,
                "max_sentences": 2,
            }
        )

    return {
        "arithmetic": arithmetic,
        "logic_compare": logic_compare,
        "instruction_following": instruction_following,
    }


def _build_recursive_passages() -> list[str]:
    return [
        "Reading books every day helps people discover new ideas, understand different perspectives, and express their thoughts more clearly in conversation.",
        "When clouds gather high in the cool afternoon sky, tiny droplets of water join together until they become heavy enough to fall as gentle rain.",
        "A well-organized kitchen saves time during busy mornings because every spoon, bowl, and pan sits right where you expect to find it.",
        "Walking through a quiet park after work gives the mind a chance to slow down, notice the trees, and breathe fresh air.",
        "Good friends listen carefully when someone is worried, offer honest encouragement, and celebrate small victories together.",
        "In a small mountain town, the baker wakes before sunrise to knead dough, heat the stone oven, and fill the street with the scent of warm bread.",
        "Careful gardeners watch the soil after spring rain so young seedlings receive enough sunlight without drying out in the afternoon breeze.",
        "Learning a musical instrument takes patience because steady daily practice trains both the fingers and the ear over many months.",
        "Along the rocky coastline, tall lighthouses still guide small fishing boats safely past shallow reefs whenever thick fog rolls across the bay.",
        "Writing down a simple plan before starting a busy day helps keep important tasks clear and prevents small details from being forgotten.",
        "Clear rivers carry melted snow down from high peaks through quiet forests before reaching wide valleys and coastal harbors.",
        "Sharing a warm meal around a wooden table gives families a peaceful moment to trade stories from the day.",
    ]


def collect_benchmark_prompts(bench: dict) -> list[tuple[str, str]]:
    """Return list of (item_id, lowercased_prompt) for all 4 capability pillars."""
    out: list[tuple[str, str]] = []
    for cat in bench["grounded_trust"].values():
        for item in cat:
            out.append((item["id"], item["question"].strip().lower()))
    for cat in bench["tool_calibration"].values():
        for item in cat:
            out.append((item["id"], item["prompt"].strip().lower()))
    for item in bench["multi_turn_memory"]:
        out.append((f"{item['id']}_t1", item["turn1"].strip().lower()))
        out.append((f"{item['id']}_t2", item["turn2"].strip().lower()))
    for cat in bench["core_reasoning"].values():
        for item in cat:
            out.append((item["id"], item["prompt"].strip().lower()))
    return out


def check_contamination(bench: dict) -> tuple[list[str], list[str]]:
    """Verify zero overlap between LittleBit-Core-Bench and all local training data & SFT generators."""
    bench_prompts = collect_benchmark_prompts(bench)
    bench_set = {p for _, p in bench_prompts}

    static_prompts: set[str] = set()
    for u, _ in CORE_CHAT_EXAMPLES:
        static_prompts.add(u.strip().lower())
    for q, _, _, _ in TOOL_SEARCH_EXAMPLES:
        static_prompts.add(q.strip().lower())
    for turns in CORE_MULTI_TURN_EXAMPLES:
        for u, _ in turns:
            static_prompts.add(u.strip().lower())
    for q, _ in build_diverse_search_examples(seed=42):
        static_prompts.add(q.strip().lower())
    for q, _ in build_math_examples(max_examples=5000, seed=42):
        static_prompts.add(q.strip().lower())

    overlaps: list[str] = []
    for item_id, p in bench_prompts:
        if p in static_prompts:
            overlaps.append(f"static_or_sft_generator:{item_id}:{p}")

    scanned: list[str] = ["src/chat_data.py:CORE_CHAT_EXAMPLES", "src/streaming_data.py:{TOOL_SEARCH_EXAMPLES,CORE_MULTI_TURN_EXAMPLES,build_diverse_search_examples,build_math_examples}"]

    for dname in ("data", "data_v3", "data_v4", "data_v5", "data_v6", "data_v7"):
        ddir = ROOT / dname
        train_pt = ddir / "chat_train.pt"
        if not train_pt.exists():
            continue
        tok_path = ddir / "tokenizer.json"
        if not tok_path.exists():
            tok_path = ROOT / "data_v3" / "tokenizer.json"
        if not tok_path.exists():
            continue
        tok = SimpleTokenizer.from_file(tok_path)
        items = torch.load(train_pt, map_location="cpu", weights_only=False)
        scanned.append(f"{dname}/chat_train.pt ({len(items)} items)")
        for inp, _ in items:
            decoded = tok.decode(inp.tolist(), skip_special_tokens=True).lower()
            for line in decoded.splitlines():
                if line.startswith("user: "):
                    u_txt = line[6:].strip()
                    if u_txt in bench_set:
                        overlaps.append(f"{dname}/chat_train.pt:{u_txt}")

    return overlaps, scanned


def build_benchmark() -> dict:
    return {
        "name": "LittleBit-Core-Bench",
        "version": "1.0",
        "description": "Frozen plain-slate general English benchmark for base LittleBitRecursiveLM (no domain trivia, no coding).",
        "grounded_trust": {
            "invented_facts": _build_invented_facts(),
            "counterfactual": _build_counterfactual(),
            "unanswerable": _build_unanswerable(),
            "name_swap": _build_name_swap(),
        },
        "tool_calibration": _build_tool_calibration(),
        "multi_turn_memory": _build_multi_turn_memory(),
        "core_reasoning": _build_core_reasoning(),
        "recursive_passages": _build_recursive_passages(),
    }


def main() -> None:
    bench = build_benchmark()
    overlaps, scanned = check_contamination(bench)
    print(f"Contamination audit scanned {len(scanned)} sources:")
    for s in scanned:
        print(f"  - {s}")
    if overlaps:
        raise RuntimeError(f"Contamination detected ({len(overlaps)}): {overlaps[:10]}")
    print("Contamination audit: 0 overlaps found.")

    BENCH_OUT.parent.mkdir(parents=True, exist_ok=True)
    BENCH_OUT.write_text(json.dumps(bench, indent=2), encoding="utf-8")

    gt_n = sum(len(v) for v in bench["grounded_trust"].values())
    tc_n = sum(len(v) for v in bench["tool_calibration"].values())
    mm_n = len(bench["multi_turn_memory"])
    cr_n = sum(len(v) for v in bench["core_reasoning"].values())
    print(f"Wrote frozen {BENCH_OUT} (v{bench['version']}): grounded={gt_n}, tool={tc_n}, memory={mm_n}, reasoning={cr_n}, total={gt_n+tc_n+mm_n+cr_n}")


if __name__ == "__main__":
    main()
