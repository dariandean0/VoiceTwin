"""Recreate the included original, non-overlapping prompt sets."""
import csv
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TRAIN_STARTERS = [
    'The weather cleared up just as we arrived at the park.',
    'I forgot my notebook at home and had to borrow some paper.',
    'The bus was running a few minutes late this afternoon.',
    'My friend suggested trying a different restaurant after class.',
    'We spent the evening comparing photographs from our trip.',
    'The new coffee shop opened across the street last Friday.',
    'I usually listen to music while organizing my desk.',
    'The little bookstore has a surprisingly large history section.',
    'I made breakfast before checking my messages this morning.',
    'My camera battery died right before the sunset.',
    'It was difficult to hear the announcement over the crowd.',
    'The blue jacket was hanging behind the kitchen door.',
    'I always double-check the address before leaving the house.',
    'We found a quiet trail just outside the city.',
    'The meeting started late because the projector stopped working.',
    'After the storm, the air smelled fresh and cool.',
    'A small dog waited patiently beside the sidewalk.',
    'I wrote down three ideas before opening my laptop.',
    'The museum exhibit featured paintings from several countries.',
    'Tomorrow I want to take a few portraits near the river.',
    'The package arrived sooner than I expected.',
    'She brought an extra umbrella in case it rained.',
    'We ordered sandwiches and sat outside in the shade.',
    'The lecture introduced a problem I had never considered.',
    'He carefully adjusted the tripod before taking the picture.',
    'Our neighbor grows tomatoes and peppers in the garden.',
    'The flight was delayed because of heavy fog.',
    'I packed a warm sweater for the weekend.',
    'The answer became obvious after we drew a diagram.',
    'Please turn the volume down while I finish this call.',
    'The train crossed the bridge just before midnight.',
    'I watched the sunrise from the balcony yesterday.',
    'This recipe tastes better with fresh lemons.',
    'We practiced the presentation together after dinner.',
    'The old bicycle needs a new tire and a little paint.',
    'I had to restart the computer after the update.',
    'A gentle breeze moved the curtains near the window.',
    'The short documentary explained how coral reefs grow.',
    'We stopped for water before climbing the final hill.',
    'I sent the revised document to my teammates.',
    'The bright orange sign was easy to spot from the road.',
    'Every winter, our family makes soup on cold evenings.',
    'It took several attempts to solve the coding problem.',
    'The cat curled up beside the heater and fell asleep.',
    'I prefer to arrive early when I have an appointment.',
    'My phone showed a reminder about the appointment.',
    'A group of students waited outside the lecture hall.',
    'The curtains blocked most of the afternoon sunlight.',
    'The park has a beautiful path along the lake.',
    'I used a clean towel to dry the glass.',
    'We wanted a simple design without too many buttons.',
    'He checked the map before choosing a new route.',
    'The library was quieter than usual on Sunday.',
    'The photograph looked sharper after a small adjustment.',
    'I left a note on the table for my roommate.',
    'The flowers opened after several days of warm weather.',
    'A yellow taxi stopped near the corner.',
    'The basketball game went into overtime last night.',
    'We compared two solutions and selected the simpler one.',
    'The red mug had a small chip near its handle.',
    'I saved the files in a separate folder for safety.',
    'Everyone laughed when the microphone made a strange noise.',
    'The grocery store closes earlier during the holidays.',
    'My brother recommended a movie I had never seen.',
    'I tried to keep a steady pace during the run.',
    'The teacher asked us to explain our results.',
    'The hotel room overlooked a busy downtown street.',
    'We spent the afternoon exploring the science museum.',
    'She opened the window to let in some fresh air.',
    'The computer finished processing the file overnight.',
    'Our friends made plans for a weekend road trip.',
    'I noticed a colorful mural behind the cafe.',
    'The delivery truck stopped near the apartment building.',
    'We decided to walk because the destination was close.',
    'The soup was too hot to eat immediately.',
    'The photographer waited until the clouds moved away.',
    'I finally found the charging cable in my backpack.',
    'The city lights reflected across the wet pavement.',
    'The new camera lens made the background look softer.',
    'A sudden gust of wind knocked over the empty chair.',
    'The software update introduced several useful shortcuts.',
    'I kept the receipt in case I needed a refund.',
    'We visited a small beach near the northern coast.',
    'The music faded as the final scene ended.',
    'I prefer reading detailed instructions before starting.',
    'The hikers reached the campsite before dark.',
    'I wrote a short summary at the end of the report.',
    'The street became crowded after the concert finished.',
    'A few minutes of practice helped me feel more confident.',
    'The teacher explained the difference using a simple example.',
    'Our team scheduled another meeting for Thursday afternoon.',
    'The first attempt failed, but the second one worked.',
    'I put my headphones away before the conversation started.',
    'There was a long line at the bakery this morning.',
    'We took another photograph with better lighting.',
    'The remote control was underneath the couch cushion.',
    'I want to learn how to edit short cinematic videos.',
    'The rain stopped before we reached the parking lot.',
    'My notes were easier to read after I organized them.',
    'The room sounded different after we closed the curtains.',
]

TRAIN_SCENES = [
    'the quiet waterfront', 'a crowded city market', 'a peaceful mountain trail',
    'the university library', 'a small photography studio', 'a neighborhood park',
    'the local train station', 'a bright art gallery', 'an old stone bridge',
    'the community garden', 'a busy downtown cafe', 'the public science museum',
    'a sunny basketball court', 'a narrow hiking path', 'the waterfront restaurant',
    'a quiet residential street', 'the campus computer lab', 'a nearby record shop',
    'the forest lookout', 'the historical town square'
]
TRAIN_ACTIONS = [
    'I took several photographs near {} before heading home.',
    'We met our friends at {} early in the morning.',
    'The afternoon light made {} look completely different.',
    'I stopped for a few minutes to explore {}.',
    'A short conversation about {} changed our plans.',
    'We checked the weather before traveling to {}.',
    'The group agreed to visit {} after lunch.',
    'I enjoyed spending a quiet afternoon near {}.',
]
TRAIN_DETAILS = [
    ('a small silver camera', 'inside my backpack'),
    ('a faded blue notebook', 'on the wooden table'),
    ('a pair of wireless headphones', 'beside the window'),
    ('a warm green jacket', 'behind the door'),
    ('a printed city map', 'under the chair'),
    ('an empty glass bottle', 'next to the sink'),
    ('a folded paper schedule', 'inside the drawer'),
    ('a bright red umbrella', 'near the entrance'),
    ('a portable charger', 'on the kitchen counter'),
    ('an old black backpack', 'beside the sofa'),
]

VALIDATION = [
    'The silver train arrived at the station just after sunrise.',
    'I remembered to charge my phone before leaving for class.',
    'A quiet piano melody played in the next room.',
    'We organized the photographs by date and location.',
    'The orange bicycle was parked outside the grocery store.',
    'My friend explained the instructions in a different way.',
    'The clouds moved quickly across the bright afternoon sky.',
    'She carried two paper bags into the kitchen.',
    'I checked the microphone before starting the recording.',
    'The documentary focused on people who restore old buildings.',
    'We arrived early enough to find seats near the front.',
    'A new idea came to me during the walk home.',
    'The tiny bookstore sold maps and postcards by the counter.',
    'I adjusted the screen brightness to read the article.',
    'Our team reviewed the schedule before making a decision.',
    'The evening breeze made the room feel cooler.',
    'He carried the empty boxes into the storage room.',
    'I placed the keys in the same spot as yesterday.',
    'The museum guide pointed toward the final exhibition.',
    'We watched a short film about life in the desert.',
    'The blue notebook contained sketches from last summer.',
    'She recommended a quiet place to watch the sunset.',
    'I sent a message asking whether the meeting had moved.',
    'The photographer turned around to capture the reflection.',
    'We compared the two recordings using headphones.',
    'The traffic was unusually light on the way to campus.',
    'He carefully closed the door to avoid making noise.',
    'The warm bread smelled wonderful when it came out.',
    'I kept my voice relaxed during the practice recording.',
    'The temperature dropped sharply during the evening.',
    'We found a faster way to organize the files.',
    'The wooden bench overlooked a quiet patch of water.',
    'A sudden thunderstorm interrupted our afternoon plans.',
    'I explained the experiment to a friend over lunch.',
    'The camera focused on the person near the center.',
]

TEST = [
    'The photographer captured an incredible view of the mountains just before sunset.',
    'Please leave the blue folder on the desk beside the window.',
    'At seven thirty, the train crossed the bridge into the city.',
    'I ordered a vegetable sandwich and a glass of cold water.',
    'The museum will close early because of tomorrow’s event.',
    'Our final presentation includes three charts and a short demonstration.',
    'A small brown dog ran across the empty basketball court.',
    'The new computer completed the difficult task in less than a minute.',
    'She carefully placed the camera inside its protective case.',
    'We walked through the quiet streets after the concert ended.',
    'The restaurant served fresh pasta with tomatoes and basil.',
    'I forgot my umbrella, even though the forecast predicted rain.',
    'The science teacher showed us a model of the solar system.',
    'A beautiful reflection appeared on the surface of the lake.',
    'Could you remind me to send the report before Friday?',
    'The hiking trail was steeper than we originally expected.',
    'My favorite part of the trip was visiting the old lighthouse.',
    'The package contained a charger, a notebook, and a small tripod.',
    'We should compare the results before deciding which model performed better.',
    'The singer paused briefly before starting the final verse.',
    'I spent thirty minutes editing the video on my laptop.',
    'The flight departed at nine fifteen on a cloudy morning.',
    'The first paragraph was easy to understand, but the second was confusing.',
    'A group of visitors gathered near the entrance to the gallery.',
    'There were twelve colorful balloons tied to the wooden railing.',
    'The quiet apartment had large windows facing the west.',
    'My friend wanted to see the waterfall before it got dark.',
    'We tested the microphone again to make sure the recording was clear.',
    'The small bakery on the corner sells excellent cinnamon rolls.',
    'Every member of the group contributed to the final experiment.',
]


def main():
    train = TRAIN_STARTERS.copy()
    train.extend(pattern.format(place) for pattern, place in product(TRAIN_ACTIONS, TRAIN_SCENES))
    train.extend(f'I left {object_name} {location} before going outside.'
                 for object_name, location in TRAIN_DETAILS)
    train.extend(f'After lunch, we carefully moved {object_name} {location}.'
                 for object_name, location in TRAIN_DETAILS)
    assert len(set(train)) == len(train)
    assert not (set(train) & set(VALIDATION))
    assert not (set(train) & set(TEST))
    assert not (set(VALIDATION) & set(TEST))
    rows = []
    for split, sentences in [('train', train), ('validation', VALIDATION), ('test', TEST)]:
        for index, sentence in enumerate(sentences, start=1):
            rows.append({'id': f'{split}_{index:03d}', 'split': split, 'text': sentence})
    with (ROOT / 'prompts.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=['id', 'split', 'text'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Generated {len(train)} train, {len(VALIDATION)} validation, and {len(TEST)} test prompts.')


if __name__ == '__main__':
    main()
