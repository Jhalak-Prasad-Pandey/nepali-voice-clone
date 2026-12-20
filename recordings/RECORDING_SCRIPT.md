# Recording script

Used by [docs/tutorial/01-record-your-voice.md](../docs/tutorial/01-record-your-voice.md). `scripts/data/prep_data.py` reads the numbered lines below
(`NN. sentence`), so you can replace them with your own sentences: keep the `NN. ` format.

## How to record (this matters more than the model)

- **Quiet room.** No fan, AC, TV, or traffic. A room with curtains or a bed and clothes absorbs echo; avoid an empty, tiled room.
- **Phone or mic about 15–20 cm from your mouth**, a little to the side so your breath doesn't pop.
- **Calm, natural voice**, the way you'd like the clone to sound. Not too fast, not shouting.
  (On Swar's tests a calm prompt gave about 12% errors and an annoyed one about 35%.)
- **One file per sentence**, named by its number: `recordings/part_a/01.m4a`, `02.m4a`, ... (`.wav`, `.mp3`, `.ogg`
  also work; they are converted). Leave half a second of silence before and after; the edges are trimmed.
- If you stumble, record that sentence again and overwrite the file.
- **Read exactly what's written.** The model copies the transcript, so a mismatch hurts quality.
- Use your phone's normal voice recorder at its highest quality. Avoid WhatsApp voice notes, which are heavily compressed.

## Part A — 30 sentences (about 3–4 minutes total)

01. नमस्ते, मेरो नाम के हो भनेर सोध्नुभयो?
02. आज काठमाडौँमा मौसम धेरै राम्रो छ।
03. मलाई नेपाली खाना, विशेष गरी दालभात तरकारी मन पर्छ।
04. हामी बिहान सबेरै उठेर घुम्न जान्छौँ।
05. यो किताब पढेपछि मैले धेरै कुरा सिकेँ।
06. उनको छोरा र छोरी दुवै विद्यालय जान्छन्।
07. पहाड र हिमालको दृश्य साँच्चै मनमोहक छ।
08. कृपया ढोका बिस्तारै बन्द गर्नुहोस्।
09. त्यो पसलमा सयौँ थरीका सामान पाइन्छ।
10. ज्ञान र क्षमताले मात्र मानिस ठूलो हुन्छ।
11. वर्षाको पानीले खेतबारी हरियाली भयो।
12. बुबाआमाले हामीलाई सधैँ माया गर्नुहुन्छ।
13. रू एक हजार दुई सय पचास तिर्नुपर्‍यो।
14. नब्बे प्रतिशत विद्यार्थी परीक्षामा उत्तीर्ण भए।
15. कम्प्युटर र इन्टरनेटले संसार नजिक बनायो।
16. मोबाइल फोनमा धेरै उपयोगी एप छन्।
17. सिंहको गर्जन जंगलभरि गुन्जियो।
18. अंकगणित र विज्ञान मेरा मनपर्ने विषय हुन्।
19. भोलि बिहान हामी गाउँतिर जाने योजना छ।
20. हिजो साँझ आकाशमा राम्रो इन्द्रेणी देखियो।
21. चिया पिउँदै हामीले लामो कुराकानी गर्‍यौँ।
22. ठूलो स्वरमा नबोल्नुहोस्, बच्चा सुतिरहेको छ।
23. डाक्टरले बिरामीलाई औषधि खान सल्लाह दिए।
24. फूलको बगैँचामा रंगीचंगी पुतली उडिरहेका छन्।
25. घरको छानामा घाम लाग्दा न्यानो हुन्छ।
26. ऋतुअनुसार हाम्रो खानपान पनि फेरिन्छ।
27. औँलामा औँठी लगाएर उनी मुस्कुराइन्।
28. प्रधानमन्त्रीले राष्ट्रलाई सम्बोधन गर्नुभयो।
29. सडकमा सावधानीपूर्वक हिँड्नुहोस्।
30. झरनाको शीतल पानीले मन प्रफुल्ल भयो।

## Part B — natural talk (1–2 minutes, one file)

Save as `recordings/free_talk.m4a` (or .wav ...). Talk naturally in Nepali about anything: your day, your work, your
content. This captures your real conversational tone and pace, and **a piece of it usually makes the best cloning
reference**. No script needed: it is cut at pauses and transcribed by ASR; then you correct the transcripts by ear.
Don't say personal details (address, phone number) or leave those pieces out later.

## Part C — only for fine-tuning

30–60+ minutes of clean speech. For example, read Nepali articles or stories paragraph by paragraph, or use
existing clean recordings from your videos or podcasts (just your voice, no music). Long takes with restarts and
mistakes are OK if you have the script: `scripts/data/align_drafts.py` cuts out the clean phrases
(see [04-build-a-dataset.md](../docs/tutorial/04-build-a-dataset.md)). Skip this until zero-shot cloning disappoints you.
