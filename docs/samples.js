// Generated verbatim from verified stock-model benchmark outputs.
window.GRAIL_SAMPLES = [
  {
    "id": "boredom-q36",
    "domain": "Literary Essay",
    "domainTag": "literary",
    "title": "The Uses of Boredom",
    "model": "Qwen3.6-35B-A3B",
    "modelTag": "qwen36",
    "mode": "GRAIL-SC-SMC (K=3, B=6)",
    "featured": true,
    "baseNote": "Standard min_p (T=0.8, min_p=0.05)",
    "baseMetrics": [
      {
        "label": "Words",
        "val": "354"
      },
      {
        "label": "Mesmer Human",
        "val": "0.0%",
        "good": false
      },
      {
        "label": "Desklib AI",
        "val": "100.0%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "98.7%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "98.7%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.210",
        "good": false
      },
      {
        "label": "Blind Gemma-4 Judge",
        "val": "9/10/8",
        "good": true
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "328"
      },
      {
        "label": "Mesmer Human",
        "val": "98.8%",
        "good": true
      },
      {
        "label": "Desklib AI",
        "val": "1.5%",
        "good": true
      },
      {
        "label": "TMR AI",
        "val": "88.6%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "5.1%",
        "good": true
      },
      {
        "label": "Stem Echo",
        "val": "0.170",
        "good": true
      },
      {
        "label": "Blind Gemma-4 Judge",
        "val": "9/9/9",
        "good": true
      }
    ],
    "baseText": "In a world that is always on, always connected, and always rushing to the next thing, boredom is increasingly rare. The phenomenon of boredom is not a new one, but in our contemporary moment, it has become almost impossible. We are constantly inundated with stimuli that keep us engaged and entertained. But the truth is that boredom is not something to be feared or avoided; it is a necessary and valuable part of the human experience.\n\nIn this article, we will explore the uses of boredom and why it is important to embrace it.\n\nBoredom and Creativity\n\nOne of the most significant uses of boredom is that it can lead to creativity. When we are bored, our minds are free to wander and explore new ideas and possibilities. Without the constant distraction of technology and other stimuli, we are able to tap into our imagination and come up with new and innovative solutions to problems.\n\nIn fact, many great thinkers and artists throughout history have credited boredom as a catalyst for their creativity. For example, Albert Einstein was known to take long walks in nature when he was stuck on a problem, and J.K. Rowling has said that it was while sitting on a delayed train that she came up with the idea for Harry Potter.\n\nBoredom and Self-Reflection\n\nAnother important use of boredom is that it can lead to self-reflection. When we are bored, we are forced to confront our own thoughts and feelings, which can be uncomfortable but ultimately rewarding. Boredom provides an opportunity to examine our values, goals, and priorities, and to consider what we want out of life.\n\nIn a world that is constantly telling us what to do and what to want, boredom can be a powerful tool for self-discovery. It allows us to step back from the noise and distraction of the world around us and to listen to our own inner voice.\n\nBoredom and Mindfulness\n\nBoredom is also closely related to mindfulness. When we are bored, we are often aware of our surroundings and our thoughts in a way that we are not when we are distracted.",
    "grailText": "Boredom isn't quite like sleepiness. If you start to nod off, you may still try to stay awake, if you've got somewhere you need to be, someone you need to see, or only just a hotel room to get to before you can fall into a well-deserved slumber.\n\nThe emotional discomfort of boredom is more like how uncomfortable it is at a party of which you disapprove, for moral or cultural reasons. You want to leave, but can't. You're just sitting there, staring at the walls, and counting the annoying little flashes of light. Or – as Samuel Johnson once did – sitting in an uninteresting conversation. 'I was desperate for a quarrel', he wrote, 'but nobody chose to give me the pleasure.'\n\nBoredom gets mixed up with sleepiness, because both are states of under-stimulation, but sleepiness at least comes with hopes. Once you've closed your eyes and let the moment take you, there's something restorative in the waiting. Boredom has none of that. It has no clear way out, past the journey to sleep. It has no obvious route to a better future.\n\nIn his 1933 autobiography Franz Werfel described his first encounter with boredom at the age of five, caused by doing absolutely nothing. 'From now on the thing I fear most of all in life is boredom. Even as a child I have a feeling that something was then being told to me out of the depths of human experience.' And he was right. Boredom was going to determine his life. But the same is true for many of us. It's been getting better tracked down, recently, by psychologists and neuroscientists. Boredom is important.\n\nBoredom is a desire for satisfaction, plus a lack of ability to meet it, at least right now. Boredom is why we feel stuck, and frustrated, and tired."
  },
  {
    "id": "btrees-chat",
    "domain": "Systems Engineering",
    "domainTag": "systems",
    "title": "Why B-Trees Still Beat LSM-Trees on Read-Heavy Workloads",
    "model": "Qwen3.6-35B-A3B (Chat Mode)",
    "modelTag": "qwen36",
    "mode": "GRAIL-SC (Anchor-Refreshed)",
    "featured": true,
    "baseNote": "Standard min_p (Chat Mode, T=0.8, min_p=0.05)",
    "baseMetrics": [
      {
        "label": "Words",
        "val": "768"
      },
      {
        "label": "Desklib AI",
        "val": "95.0%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "6.6%",
        "good": true
      },
      {
        "label": "ModernBERT AI",
        "val": "98.8%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.201",
        "good": false
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "589"
      },
      {
        "label": "Desklib AI",
        "val": "4.1%",
        "good": true
      },
      {
        "label": "TMR AI",
        "val": "1.8%",
        "good": true
      },
      {
        "label": "ModernBERT AI",
        "val": "1.7%",
        "good": true
      },
      {
        "label": "Stem Echo",
        "val": "0.124",
        "good": true
      },
      {
        "label": "Blind Gemma-4 Judge",
        "val": "9/9/9",
        "good": true
      }
    ],
    "baseText": "The enduring dominance of B-trees in read-heavy, low-latency transactional systems is not merely a relic of legacy architecture but a testament to the profound physical advantages of in-place updates and predictable memory access patterns. While Log-Structured Merge Trees (LSM-trees) have revolutionized write-throughput for massive-scale storage engines by amortizing random writes into sequential appends, they introduce a suite of structural penalties that become glaring liabilities when the workload shifts toward frequent, concurrent point lookups. The fundamental divergence lies in how these two data structures map logical keys to physical disk locations. B-trees maintain a relatively stable mapping where a key resides in a predictable page, whereas LSM-trees scatter data across multiple immutable Sorted String Tables (SSTables) at varying levels of a hierarchy. This architectural choice creates a complex interplay of read amplification, cache inefficiency, and tail-latency spikes that LSM-trees struggle to mitigate without significant resource expenditure.\n\nAt the heart of the LSM-tree’s read disadvantage is the phenomenon known as read amplification. In a B-tree, a point lookup requires traversing from the root to a leaf node, typically involving a small, fixed number of page fetches, usually between two and four for modern tree depths. Each fetch retrieves a contiguous block of data, maximizing the utility of the disk’s sequential read capabilities and the operating system’s page cache. Conversely, an LSM-tree must probe every level of its hierarchy to answer a single query. If a key has been updated multiple times, the most recent value may reside in the memtable, the oldest in an L0 SSTable, and intermediate versions in higher levels. To resolve the true value, the engine must perform a merge operation, checking for tombstones and newer versions across these disjoint files. This process multiplies the number of I/O operations required per logical read. Even with sophisticated optimizations like Bloom filters, which prune non-existent keys at each level, the sheer volume of potential disk accesses remains significantly higher than the deterministic path of a B-tree.\n\nThe reliance on Bloom filters to mitigate read amplification introduces its own set of trade-offs, primarily concerning false positives and memory overhead. A Bloom filter is a space-efficient probabilistic data structure used to test whether an element is a member of a set. In the context of LSM-trees, each SSTable level often maintains its own Bloom filter to avoid unnecessary disk reads for keys that do not exist in that specific file. However, Bloom filters are not perfect; they can return false positives, indicating that a key exists in a file when it actually does not. In a multi-level hierarchy, a false positive at a lower level triggers a disk seek that yields no useful data, forcing the engine to continue probing subsequent levels. Under mixed concurrent loads, where many threads are querying different keys, these false positives accumulate, leading to wasted I/O bandwidth and increased contention on the storage subsystem. Furthermore, maintaining accurate Bloom filters for billions of SSTables consumes substantial RAM, limiting the number of levels that can be efficiently pruned and forcing more physical reads than a B-tree would ever require.\n\nCompaction, the background process responsible for merging SSTables and reclaiming space, further exacerbates the performance gap during read-heavy operations. Compaction is inherently expensive, generating massive amounts of sequential write I/O as it reads existing SSTables and writes merged results to new files. This process creates I/O spikes that compete directly with foreground read requests for disk bandwidth and controller attention. In a B-tree, updates are in-place, meaning that writing a new value simply overwrites the old one within the existing page structure. This results in minimal additional I/O overhead, as the page is already allocated and often cached. LSM-trees, however, treat every update as a new append, leaving the old data as garbage until compaction occurs. This means that the storage engine is constantly managing the lifecycle of dead data, and during peak compaction periods, the latency for new reads can spike unpredictably as the disk controller prioritizes the massive sequential writes of the compaction thread.\n\nPage-cache locality presents another critical advantage for B-trees in read-heavy scenarios. Because B-trees store data in a hierarchical but physically contiguous manner, recently accessed nodes are likely to remain in the CPU’s page cache. When a subsequent query accesses a nearby key, the probability of a cache hit is high due to spatial locality. The OS can prefetch adjacent pages, anticipating further reads. LSM-trees, by contrast, scatter data across many small, immutable files. Even if a key is found in the memtable or a single SSTable, the memory footprint of the LSM structure is fragmented.",
    "grailText": "When you query a database, the hardware does not care about your algebra. It cares about electrons moving through transistors and magnetic flux switching in platters or charge traps in silicon. To understand why traditional B-trees often beat Log-Structured Merge-trees, specifically for point lookups, you have to look past SQL execution plans and watch how the CPU bus, memory hierarchy, and storage controller tick. A B-tree is a balanced tree where every node lives on disk or RAM, usually in eight-kilobyte or sixteen-kilobyte pages. When you search for a specific key, the engine walks the root down to a leaf. On a hard drive, this is catastrophic. A modern spindle takes nine milliseconds to move a read/write head and wait for rotation. If your index is deep, you might spawn twelve separate mechanical seeks. That is nearly a hundred milliseconds of pure stall time. The CPU sits idle. You are bounded by the physical limitation of aluminum spinning in a vacuum. Even on solid-state drives, physical NAND cells are not scattered randomly for every random seek in a way that helps speed. While flash has no mechanical parts, the controller still has to manage wear leveling and garbage collection, and raw random IOPS have a soft ceiling usually around one hundred thousand for enterprise SAS or NVMe drives.\n\nNow look at how the operating system helps this walking process. Linux keeps a page cache in kernel memory. If you query the same B-tree leaf page twice, the second hit comes from RAM, almost instantly. But if your working set fits in RAM, index size becomes irrelevant; it is just memory copies. The B-tree node pointers are tight. You load a page, compare keys, follow a physical address offset, and load the next page. The CPU prefetcher guesses the linear scan if the tree is dense and sorts well. It works because the data is localized. The bytes you need are physically next to the bytes you just looked at. This spatial locality is cheap. The memory bus sees a tight cluster of reads. The CPU predicts the next instruction and executes it without branching penalties. This is why B-trees feel instant for targeted reads on systems with at least double the index size in RAM.\n\nContrast that with an LSM-tree. You write logs sequentially. Writing ten megabytes a second is easy; the drive heads stay in place, or the flash controller packs data into large internal pages. Read is the price you pay. To find a key, you cannot just walk down one path. The key might be in your new memory buffer, in a series of sorted string tables on disk, or you might have to sift through them all. Sorting string tables accumulate over time. You might have twenty SST files for a single shard. You have to check each one until you do not find the key. Doing twenty small random reads on disk destroys performance faster than a B-tree overhead. The LSM design solves this with Bloom filters. A Bloom filter is a bit array, maybe four kilobytes, that tells you if a key is definitely absent. It uses hash functions to smear the key across bits. If any bit is zero, the key is gone. No disk read needed. This saves a massive amount of physical I/O. But calculating the hash functions costs CPU cycles. Modern CPUs do this fast, but branch prediction can fail if the pattern is erratic."
  },
  {
    "id": "boredom-g4",
    "domain": "Literary Essay",
    "domainTag": "literary",
    "title": "The Uses of Boredom (In-Turn Chat)",
    "model": "Gemma-4-12B-it (Chat Mode)",
    "modelTag": "gemma4",
    "mode": "In-Turn GRAIL-SC (B=2, 35.7 tok/s)",
    "featured": true,
    "baseNote": "Standard min_p (Chat Mode, T=0.8, min_p=0.05)",
    "baseMetrics": [
      {
        "label": "Words",
        "val": "295"
      },
      {
        "label": "Desklib AI",
        "val": "100.0%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "98.3%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "98.8%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.242",
        "good": false
      },
      {
        "label": "Blind Qwen3.6 Judge",
        "val": "9/10/9",
        "good": true
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "318"
      },
      {
        "label": "Desklib AI",
        "val": "88.8%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "90.0%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "8.6%",
        "good": true
      },
      {
        "label": "Stem Echo",
        "val": "0.124",
        "good": true
      },
      {
        "label": "Blind Qwen3.6 Judge",
        "val": "9/9/9",
        "good": true
      }
    ],
    "baseText": "In an era defined by the relentless pursuit of stimulation, boredom has become a modern paradox. We are often-told that boredom is a state to be avoided, a void to be filled with the constant noise of social media, streaming content, and endless productivity. To be bored is to be left with nothing but one’s own thoughts, and in a fast-paced world, that can feel like an uncomfortable confrontation. However, boredom is not merely a lack of activity; it is a vital cognitive landscape. When harnessed correctly, boredom serves as the fertile soil of imagination and a necessary catalyst for psychological and creative growth.\n\nTo understand the utility of boredom, one must first distinguish between \"anxious boredom\"—the feeling of being stuck or lacking purpose—and \"recreational boredom,\" which is the quiet space where the mind is free to wander. When we are constantly stimulated by external inputs, our brains remain in a reactive state. We are reacting to notifications, responding to prompts, and consuming the ideas of others. In this state, the \"default mode network\"—a group of brain regions that becomes active when we are not focused on a specific task—remains dormant. Boredom is what activates this network. It is the \"incubation\" period of the mind.\n\nIn the realm of imagination, boredom acts as the primary spark. When the external world provides no entertainment, the mind is forced to create its own. This is the fundamental mechanism of play and creativity. A child who is bored with a set of blocks may begin to imagine them as a castle, a spaceship, or a dragon. This is the brain attempting to bridge the gap between a lack of external stimuli and a desire for engagement.",
    "grailText": "When a toddler sits on a porch swing and kicks a loose chip of paint, staring until their eyes glaze over, they are often told to go find a toy. Adults do the same, reaching into pockets for phones to kill the quiet, but we treat this stillness as a bug in the system rather than a feature. Boring moments act as the clearing in a thick woods, a patch of empty dirt where the mind finally stops running errands. Without that empty dirt, our thoughts stay jammed together like traffic, moving from one chore to another without ever actually arriving anywhere.\n\nIn everyday life, boredom works like a sourdough starter left on the counter. It is a slow fermentation. When we wash the dishes and scrub the grease from a heavy pot, and the water runs cold against our knuckles, the boredom allows the mind to drift. It provides the space to notice how the soap bubbles pop and disappear, or the way the kitchen light turns the floorboards a dusty gray. In these moments, the brain stops hunting for rewards. It stops scanning for threats or checking off items on a to-do list. When we sit in a stuffy waiting room or watch a leaf crawl down a glass pane, the internal noise finally drops. We start to hear the hum of our own internal machinery, noticing that we are hungry for a specific snack or that we are actually tired of a conversation we haven't finished yet. It is in this dull space that we pinpoint our own desires. We realize what we actually want to eat, what we actually want to say, or what part of our day feels heavy and real.\n\nThis downtime is the raw material for imagination. Imagination does not grow in a garden that is perfectly manicured and trimmed every hour. It grows in the weeds of a bored afternoon."
  },
  {
    "id": "sleep-q36",
    "domain": "Neuroscience",
    "domainTag": "science",
    "title": "Synaptic Downscaling During Slow-Wave Sleep",
    "model": "Qwen3.6-35B-A3B + Qwen3-0.6B-4bit",
    "modelTag": "qwen36",
    "mode": "Tiny-Draft + Plausibility + S1 Fork (40.9 tok/s)",
    "featured": true,
    "baseNote": "Standard min_p (T=0.8, min_p=0.05)",
    "baseMetrics": [
      {
        "label": "Words",
        "val": "292"
      },
      {
        "label": "Mesmer Human",
        "val": "0.0%",
        "good": false
      },
      {
        "label": "Desklib AI",
        "val": "100.0%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "98.7%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "98.9%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.574",
        "good": false
      },
      {
        "label": "Blind Gemma-4 Judge",
        "val": "9/7/6",
        "good": false
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "286"
      },
      {
        "label": "Mesmer Human",
        "val": "99.7%",
        "good": true
      },
      {
        "label": "Desklib AI",
        "val": "9.0%",
        "good": true
      },
      {
        "label": "TMR AI",
        "val": "3.2%",
        "good": true
      },
      {
        "label": "ModernBERT AI",
        "val": "1.6%",
        "good": true
      },
      {
        "label": "Stem Echo",
        "val": "0.196",
        "good": false
      },
      {
        "label": "Blind Gemma-4 Judge",
        "val": "9/10/9",
        "good": true
      }
    ],
    "baseText": "A new study by researchers at the University of California, Berkeley, published in the journal Science, reveals how the brain cleans itself of \"metabolic waste\" during sleep.\n\nThe researchers, including UC Berkeley neuroscientist Matthew Wilson, found that the brain's glymphatic system, which drains out waste from the brain's interstitial fluid during sleep, plays a key role in synaptic plasticity, the ability of the brain to form new memories and learn new skills.\n\nThe study, led by UC Berkeley postdoctoral scholar Xiangning Yu, found that the glymphatic system removes \"metabolic waste\" from the brain during sleep, including a protein called beta-amyloid, which is associated with Alzheimer's disease.\n\nThe researchers also found that the glymphatic system helps to restore the brain's ability to encode new patterns of neural activity, which is impaired by staying awake for extended periods.\n\nThe study suggests that the brain's glymphatic system is essential for maintaining cognitive function and preventing neurodegenerative diseases such as Alzheimer's.\n\nThe researchers also found that the glymphatic system is activated by deep sleep, which is why sleep deprivation can lead to cognitive impairment and memory loss.\n\nThe study adds to the growing body of evidence that sleep is essential for maintaining brain health and cognitive function, and highlights the importance of getting enough sleep to prevent neurodegenerative diseases.\n\nThe researchers also found that the glymphatic system is activated by deep sleep, which is why sleep deprivation can lead to cognitive impairment and memory loss.\n\nThe study suggests that the brain's glymphatic system is essential for maintaining cognitive function and preventing neurodegenerative diseases such as Alzheimer's.\n\nThe researchers also found that the glymphatic system is activated by deep sleep, which is why sleep deprivation can lead to cognitive impairment and memory loss.",
    "grailText": "Researchers at MIT have found a possible explanation: During sleep, the synapses that connect neurons in the cortex are downsized. When the neurons are restored, they are ready to learn new patterns and winnow unnecessary information. When awake, on the other hand, neural connections strengthen constantly, and the synaptic network becomes saturated.\n\nIn a paper to be published in Sleep, an MIT team including neuroscience graduate student Matt Watcharamainthorn; postdoctoral associate Yasuhiro Fujita, research scientist Emery Brown, the Edward Hood Taplin Professor of Applied Mathematics and Health Sciences & Technology and of Brain & Cognitive Sciences; and Gerald Kreitzer, an instructor of medicine at Massachusetts General Hospital, used a mathematical model to show how synaptic downscaling makes the different levels of arousal during a day's schedule possible. Their work is the subject of another paper recently posted online in Physical Review E by Watcharamainthorn, Brown, Kreitzer, and MIT math graduate student Hao Lee.\n\nWakefulness causes the \"noise\" in cortical network to grow, the MIT group shows, degrading its ability to encode patterns reliably. But going to sleep quickly restores the network's fidelity. Watcharamainthorn says the difference may be dramatic: \"It's been shown that in humans and other mammals, acute sleep deprivation … increases neural noise and severely degrades network function.\"\n\nThe MIT study also showed why applying a stimulus to the cortex, such as an instrumental melody, is most likely to alter brain chemistry when you are fresh. With the synapses downsized, a small input can exert a strong effect.\n\n\"Synaptic stimulation seems to be more impactful when you're awake and tired,\" Watcharamainthorn says. He suspects an unconscious mind is pushing you to go to sleep. \"Sleepiness is essentially an emergent property of your synaptic homeostasis.\""
  },
  {
    "id": "garage-g4",
    "domain": "Observational Prose",
    "domainTag": "literary",
    "title": "The Sound of an Empty Parking Garage",
    "model": "Gemma-4-12B-it (Chat Mode)",
    "modelTag": "gemma4",
    "mode": "In-Turn GRAIL-SC + Fork (28.2 tok/s)",
    "featured": false,
    "baseNote": "Standard min_p (Chat Mode, T=0.8, min_p=0.05)",
    "baseMetrics": [
      {
        "label": "Words",
        "val": "291"
      },
      {
        "label": "Desklib AI",
        "val": "100.0%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "98.5%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "98.7%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.192",
        "good": false
      },
      {
        "label": "Blind Qwen3.6 Judge",
        "val": "10/9/9",
        "good": true
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "307"
      },
      {
        "label": "Desklib AI",
        "val": "77.2%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "89.6%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "38.4%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.094",
        "good": true
      },
      {
        "label": "Blind Qwen3.6 Judge",
        "val": "10/9/9",
        "good": true
      }
    ],
    "baseText": "## The Architecture of Solitude: A Study of the Nocturnal Parking Garage\n\nThere is a specific category of liminality that exists only in the transition between utility and abandonment. It is the architecture of the \"in-between\"—the spaces designed for movement that are currently devoid of it. The parking garage at night is perhaps the most profound manifestation of this state. Stripped of the frantic commerce of the day, it transforms from a utilitarian vessel of transit into a cathedral of industrial solitude, defined by a peculiar geometry of light, acoustics, and an almost heavy, tactile stillness.\n\nTo enter a parking garage at night is to step into a suspension of time. During the day, these structures are defined by the friction of life: the rhythmic thrum of engines, the abrasive squeak of tires against concrete, and the hurried footsteps of the hurried. But in the nocturnal hours, the garage sheds its identity as a tool of convenience. It becomes a landscape of geometry. The concrete pillars, stripped of the context of being \"supports,\" stand as monolithic sentinels, casting long, distorted shadows that stretch across the asphalt like ink.\n\nThe light in such a space is rarely natural, and its artificiality adds to the surreal quality of the atmosphere. The overhead lamps—often hum-lit and flickering with a low-frequency buzz—do not illuminate so much as they isolate. They create islands of amber or harsh white light, surrounded by pools of impenetrable gloom. This creates a visual rhythm: a strobe-like progression of light and dark that mimics a cinematic reel. In these pools of light, the texture of the asphalt becomes hyper-visible—every crack, oil stain, and grain of grit is magnified.",
    "grailText": "The low hum of the building exists just before you step inside, a dull vibration in the concrete and steel that feels like a held breath. Once the heavy door swings shut, the noise of the street—the hiss of tires on wet asphalt and the distant, rhythmic thrum of the highway—snaps into a different category. It stops being city noise and becomes a hollow resonance. In here, the air is thick and still, carrying a damp weight that smells of old rubber and old oil. Every drop of water from a leaky roof pipe hits the concrete with a flat, dry thud, the sound traveling across the wide bays and echoing off the yellow concrete pillars. The echoes don't fade quickly; they linger for a split second, stretching out until they dissolve into the gray haze of the rafters.\n\nLight behaves differently in the rafters. It does not fall so much as it pools. The overhead lamps are spaced far apart, and they cast long, slanted cones of yellow glare that cut through the, darkness. Near each pole, the dust hangs suspended in the high beams, swirling in tiny, jagged circles. The light bleaches the tops of the parked cars, turning hoods and roofs into pale, flat plains, but it leaves the undersides in deep, oily shadows. Between the lamps, the parking stalls sink into a murky gray where the colors of the vehicles wash away. You can no longer see the difference between a charcoal sedan and a navy truck; everything blurs into a rough, matte gray. When a headlight beam from a moving car hits a far wall, it stretches the texture of the concrete, catching every pitted crater and hairline crack in the pour, sharpening the grit of the floor before fading back into the dark."
  },
  {
    "id": "maps-g4",
    "domain": "Personal Essay",
    "domainTag": "essay",
    "title": "What Paper Road Atlases Taught You About Distance",
    "model": "Gemma-4-12B-it (Chat Mode)",
    "modelTag": "gemma4",
    "mode": "In-Turn GRAIL-SC + Fork (29.4 tok/s)",
    "featured": false,
    "baseNote": "Standard min_p (Chat Mode, T=0.8, min_p=0.05)",
    "baseMetrics": [
      {
        "label": "Words",
        "val": "284"
      },
      {
        "label": "Desklib AI",
        "val": "99.9%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "97.6%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "98.6%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.174",
        "good": true
      },
      {
        "label": "Blind Qwen3.6 Judge",
        "val": "10/10/9",
        "good": true
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "316"
      },
      {
        "label": "Desklib AI",
        "val": "71.4%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "74.8%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "97.1%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.102",
        "good": true
      },
      {
        "label": "Blind Qwen3.6 Judge",
        "val": "10/10/9",
        "good": true
      }
    ],
    "baseText": "The transition from the paper road map to the turn-by-turn GPS represents more than a technological leap in navigation; it marks a fundamental shift in human cognition. It is a move from \"spatial literacy\"—the ability to conceptualize the world as a cohesive, proportional whole—to \"point-to-point\" navigation, where the world is reduced to a series of immediate instructions. In moving from paper to pixels, we have gained unparalleled precision but lost a profound sense of geographical orientation.\n\nWhen one used a paper road map, the experience of geography was holistic. A map was a piece of cartography that required the user to construct a mental model of a region. To navigate, one had to understand the relationship between points: how a mountain range dictated the curve of a highway, how a river bisected a valley, and how the distance between two towns compared to the span of a county. In this era, geography was a matter of scale. A driver had to internalize the \"geometry\" of the journey, mentally folding the paper map into their mind. This required an active cognitive effort to orient oneself—constantly reconciling the map’s \"North\" with the car’s current heading.\n\nBecause of this, getting lost on a paper map was a spatial puzzle. If one took a wrong turn, the consequence was a spatial disorientation: \"Where am I in relation to the town I left behind?\" To find one’s way back, one had had to re-orient the entire mental model. This process of \"re-centering\" was demanding, but it was also where learning occurred. It forced the traveler to notice landmarks, to understand the layout of roads, and to develop a sense of \"where\" and \"why.\"",
    "grailText": "To hold a large paper road map is to hold a giant, flat rumor of the world. When your thumb grazes the thick, matte page, you aren't just looking at a road; you are looking at the whole country at once. You see the way a river snakes through a valley for fifty miles, curving until it ducks behind a mountain range that turns gray and faded on the print. There was a physical intimacy in that kind of geography. To move your finger across a map was to perform a manual piece of surveying. You had to squint at tiny black lines to see if a town sat on a river or a main artery, and you had to grasp the sheer scale of a state by watching your finger travel across a wide, white expanse of empty dirt and woods. In those moments, \"distance\" wasn't an abstract number. It was a physical span of motion. You saw how long a drive would actually feel because you could see the tiny little dots of gas stations thinning out as the towns grew smaller and the lines grew straighter.\n\nThis kind of geography taught you the logic of the landscape. On a paper map, a detour isn't just a wrong turn; it is a geographical choice. You learned to recognize the shape of a valley or the lay of a coastal curve. If you knew the general shape of the coastline, you knew where you were even when the signs disappeared. The map taught you to think in massive chunks—the sweep of a high plain, the cluster of a metropolitan grid, the way a highway pinched in toward a bridge. It forced your brain to build a mental skeleton of the land. Because the map showed everything at once, your brain had to organize that information."
  },
  {
    "id": "sourdough-q36",
    "domain": "Science Prose",
    "domainTag": "science",
    "title": "Wild Yeast and Acid Balance in Hearth Bread",
    "model": "Qwen3.6-35B-A3B",
    "modelTag": "qwen36",
    "mode": "Cross-Frame GRAIL-SC (B=2, 36.8 tok/s)",
    "featured": false,
    "baseNote": "Standard min_p (T=0.8, min_p=0.05)",
    "baseMetrics": [
      {
        "label": "Words",
        "val": "299"
      },
      {
        "label": "Mesmer Human",
        "val": "0.0%",
        "good": false
      },
      {
        "label": "Desklib AI",
        "val": "100.0%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "98.5%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "98.9%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.447",
        "good": false
      },
      {
        "label": "Blind Gemma-4 Judge",
        "val": "4/8/7",
        "good": false
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "318"
      },
      {
        "label": "Mesmer Human",
        "val": "98.6%",
        "good": true
      },
      {
        "label": "Desklib AI",
        "val": "6.9%",
        "good": true
      },
      {
        "label": "TMR AI",
        "val": "3.3%",
        "good": true
      },
      {
        "label": "ModernBERT AI",
        "val": "1.8%",
        "good": true
      },
      {
        "label": "Stem Echo",
        "val": "0.349",
        "good": false
      },
      {
        "label": "Blind Gemma-4 Judge",
        "val": "9/9/9",
        "good": true
      }
    ],
    "baseText": "Why? The answer is wild yeast.\n\nWild yeast is the living organism that makes bread rise. It's also the source of the flavor and texture of hearth bread. Without wild yeast, a hearth bread would be a flat, dense cracker.\n\nBut wild yeast is a fickle beast. It's sensitive to temperature and humidity. It's also sensitive to acid.\n\nLet's take a look at how acid impacts hearth bread.\n\nWhat is Wild Yeast?\n\nWild yeast is a microorganism that lives in the air. It's also found on the surface of fruits and vegetables, and in the soil. When wild yeast comes into contact with flour and water, it starts to ferment the sugars in the flour.\n\nThe fermentation process produces carbon dioxide and alcohol. The carbon dioxide is what makes bread rise, and the alcohol contributes to the flavor of the bread.\n\nWild yeast is also responsible for the sour taste of sourdough bread. The acid in the bread is produced by the wild yeast as it ferments the sugars in the flour.\n\nWhat is Acid Balance?\n\nAcid balance is the ratio of acid to base in a solution. In hearth bread, the acid comes from the wild yeast, and the base comes from the flour.\n\nThe ideal acid balance for hearth bread is 4:1. This means that for every 4 parts of acid, there should be 1 part of base.\n\nIf the acid balance is too high, the bread will be sour and dense. If the acid balance is too low, the bread will be bland and flat.\n\nHow to Achieve Acid Balance in Hearth Bread\n\nThere are a few things you can do to achieve acid balance in hearth bread.\n\n1.",
    "grailText": "The difference comes from wild yeast. Every environment has its own microscopic ecology and, as far as bakers are concerned, what's under discussion here is its yeast population. Bakers work with nature when they rely on wild yeast. Factors like humidity, temperature and available food groups will cause one baker's wild yeast to multiply faster than another baker's, giving one heftier loaf and the other loaf with less oven spring.\n\nWhen a baker relies on commercial yeast, the wild yeast doesn't so much matter. And yet, bakers who use only wild yeast need to recognize more than the unpredictable, fruiting aspect to their cultures: They also need to understand the acid balance inherent within their cultures. For hearth bread, acid balance is as much a part of baker's math and percentages as flour weight, hydration or strength.\n\nThe specific tastes associated with wild yeast come from the acids they produce as they multiply. The wild yeast in one locale has evolved to have a higher tolerance for certain acids than the wild yeast in another locale (or lower tolerance for certain acids). Bakers can tell, by tasting, which acids will present best with a given wild yeast.\n\nIf bakers pull a lean hearth bread and detect primary flavors of grape, for instance, there's a good chance the acidity level is too low, and the loaves should sit longer before any heat is applied. To understand this, bakers need to think of the dough as a vat in which work is being done: The work being done is multiplication, but the products of multiplication – carbon dioxide and acids – can be measured by certain tests.\n\nCarbon Dioxide Testing Bakers can do a buoyancy test by plopping several tablespoons of water into a mixing bowl, then adding a bit of dough."
  },
  {
    "id": "garage-llama3",
    "domain": "Observational Prose",
    "domainTag": "literary",
    "title": "The Sound of an Empty Parking Garage (Llama-3.1)",
    "model": "Meta-Llama-3.1-8B-Instruct (Chat Mode)",
    "modelTag": "llama3",
    "mode": "In-Turn GRAIL-SC (B=2, 51.1 tok/s)",
    "featured": false,
    "baseNote": "Standard min_p (Chat Mode, T=0.8, min_p=0.05)",
    "baseMetrics": [
      {
        "label": "Words",
        "val": "306"
      },
      {
        "label": "Desklib AI",
        "val": "100.0%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "98.7%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "99.0%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.176",
        "good": true
      },
      {
        "label": "Blind Gemma-4 Judge",
        "val": "10/10/7",
        "good": true
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "322"
      },
      {
        "label": "Desklib AI",
        "val": "3.3%",
        "good": true
      },
      {
        "label": "TMR AI",
        "val": "91.4%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "2.9%",
        "good": true
      },
      {
        "label": "Stem Echo",
        "val": "0.092",
        "good": true
      },
      {
        "label": "Blind Gemma-4 Judge",
        "val": "10/10/9",
        "good": true
      }
    ],
    "baseText": "The Empty Garage: A Symphony of Silence\n\nAs I stepped into the abandoned parking garage, a chill ran down my spine, not from the cold, but from the eerie stillness that enveloped me. The darkness, both physical and metaphorical, was almost palpable, as if it had taken on a life of its own. The only sound, a faint hum of distant traffic, served as a reminder that the world outside was alive and thriving, while I was trapped in this cavernous, deserted space.\n\nThe first thing that struck me was the acoustics of the garage. The high ceiling, seemingly lost in the darkness, created a vast, empty chamber that amplified even the faintest of sounds. The echo of my footsteps, the creak of the rusty elevator, and the soft rustle of my clothes all reverberated through the space, creating a symphony of silence. It was as if the garage was a giant, hollow drum, waiting to be filled with the sounds of life.\n\nAs I wandered deeper into the garage, my eyes began to adjust to the darkness, and I became aware of the intricate patterns of light that danced across the walls. The faint moonlight, seeping through the narrow windows, cast long, sinuous shadows that twisted and turned, like ghostly fingers. The light, too, was a reminder of the world outside, a world that was both beautiful and cruel. In the garage, the shadows seemed to come alive, taking on a malevolent life of their own.\n\nThe stillness, however, was the most striking aspect of this abandoned space. It was as if time itself had stood still, frozen in this moment, where the only movement was the creaking of the old elevator and the occasional, distant rumble of a car driving by.",
    "grailText": "Water drips slowly from a leaky pipe near one corner, each drop echoing off the concrete walls like a miniature splash in a quiet pond. In the stillness, the sound stays suspended, unbroken by other noises, until the next droplet falls, starts a new echo. People have left – I can see they're gone from the tall rows of darkened cars, their spaces now blank stretches of asphalt.\n\nAs I stand here, streetlights above casting our rectangular shadows down, I notice the intensity of the cones of light. Each lamp must be powerful, covering blocks of parking stalls with a square of brightness that cuts the darkness. I have to squint to look into these bright areas, and when I do, the world narrows down, becoming almost pure shade when I turn away, letting my eyes adjust to the general darkness.\n\nI walk across the garages – it takes a while, two-lane streets carved out where people once parked. My footsteps are quiet, nothing scraping or buckling under my weight, though each one, kept separate by my separation from the ground, produces a distinct hollow tone that gets lost quickly. A nearby row of gates – possibly payment booths or, more likely, emergency phone stands since there's no need for kiosks in an abandoned parking garage – amount to a hollow row of low rectangles.\n\nInside a car, I notice how thoroughly dark it is inside, and how my breath makes a tiny circle of breath around my face. No car directly in front has its engine or lights on; if any of these vehicles were turned on, it would disturb the silence, filling the air with the constant extrusion of worn rubber and positioned static. Parking lines on the ground cut out every placement of parked cars into similar flat blocks of paint."
  },
  {
    "id": "repair-g4",
    "domain": "Craft Essay",
    "domainTag": "essay",
    "title": "Maintaining and Repairing an Old Steel Bicycle",
    "model": "Gemma-4-12B-it (Chat Mode)",
    "modelTag": "gemma4",
    "mode": "In-Turn GRAIL-SC + Fork (28.0 tok/s)",
    "featured": false,
    "baseNote": "Standard min_p (Chat Mode, T=0.8, min_p=0.05)",
    "baseMetrics": [
      {
        "label": "Words",
        "val": "296"
      },
      {
        "label": "Desklib AI",
        "val": "100.0%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "98.6%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "98.8%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.199",
        "good": false
      },
      {
        "label": "Blind Qwen3.6 Judge",
        "val": "9/9/8",
        "good": true
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "316"
      },
      {
        "label": "Desklib AI",
        "val": "97.4%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "97.2%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "26.7%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.120",
        "good": true
      },
      {
        "label": "Blind Qwen3.6 Judge",
        "val": "9/9/9",
        "good": true
      }
    ],
    "baseText": "In an era defined by planned obsolescence and the \"disposable\" economy, there is a profound, almost subversive joy in maintaining an old steel bicycle. While modern cycling technology offers lightweight alloys, carbon fiber frames, and sophisticated integrated electronics, the act of restoring and riding a vintage steel bike offers a unique blend of practical logic and psychological fulfillment. It is a shift from being a consumer of products to a steward of machines.\n\nThe practical logic of maintaining an old steel bicycle is rooted in the principles of engineering and economics. Steel is, by its nature, a robust and forgiving material. Unlike modern carbon fiber, which can be temperamental and requires precise, often expensive handling, a high-quality steel frame is durable and predictable. It can endure heavy loads, rough terrain, and the rigors of time without structural fatigue. When one repairs a steel bike, they are working with a material that has already proven its longevity.\n\nFurthermore, the economics of repair favor the enthusiast. Replacing a bicycle involves a significant capital outlay—a \"sunk cost\" that is immediate and total. In contrast, maintaining an old bike allows for a modular approach to investment. One can replace a worn drivetrain, swap out tires, or refresh bearings as needs arise. This allows for a more nuanced, gradual investment where the bike is improved incrementally. By repairing what one already owns, the owner bypasses the depreciation of a new purchase, retaining the \"equity\" of the original frame while upgrading the components.\n\nBeyond the practicalities of cost and durability, there lies a deep sense of personal satisfaction in the mechanics of repair. There is a profound psychological reward in understanding the \"why\" behind a machine's movement.",
    "grailText": "There is a particular weight to a steel bike and a specific way it anchors you to the pavement. When you shift your weight into a turn, you feel the metal frame resist and lean, conveying a solid, stubborn geometry that carbon fiber and aluminum lack. To keep this bike in motion instead of trading it for a sleek, hollow-framed model is a choice rooted in a durable kind of common sense. When you own an old steel bicycle, you own every single bolt, every faded spoke, and every chipped flake of paint on the frame. You understand the geography of the machine. You know exactly which, crank arm creaks when you put power into the pedals and which cable housing fizzes with grit. This intimacy creates a sense of competence that disappears the moment you buy something new off a shelf.\n\nThe practical logic lies in the transparency of the mechanics. An old bicycle is honest. When a chain begins to slip or a gear skips, the problem presents itself in a language you can interpret. You can pull the chain off, wipe away the black grease with a rag, and thread it back onto the teeth. You can soak a rusty bolt in oil, scrub it with a wire brush until the threads are clear, and crank it until it seats perfectly firm. These are honest verbs. You aren't just consuming a product; you are preserving a machine. When you replace a tire that has gone slick and square, you are restoring a grip on reality. You can see the progress of your own labor in the shine of a polished rim and the smooth, silent rotation of a freshly greased bottom bracket. Repairing the bike means you never have to learn a new set of proprietary parts or complex gear ratios. The mechanics stay the same for decades."
  },
  {
    "id": "tcp-q36",
    "domain": "Systems Engineering",
    "domainTag": "systems",
    "title": "Why 99th-Percentile TCP Tail Latency Dominates Distributed Systems",
    "model": "Qwen3.6-35B-A3B",
    "modelTag": "qwen36",
    "mode": "Dual-Failure Cross-Frame + S1 Fork (28.7 tok/s)",
    "featured": false,
    "baseNote": "Standard min_p (T=0.8, min_p=0.05)",
    "baseMetrics": [
      {
        "label": "Words",
        "val": "255"
      },
      {
        "label": "Mesmer Human",
        "val": "0.0%",
        "good": false
      },
      {
        "label": "Desklib AI",
        "val": "99.8%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "89.3%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "3.2%",
        "good": true
      },
      {
        "label": "Stem Echo",
        "val": "0.346",
        "good": false
      },
      {
        "label": "Blind Gemma-4 Judge",
        "val": "9/10/0",
        "good": false
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "248"
      },
      {
        "label": "Mesmer Human",
        "val": "0.0%",
        "good": false
      },
      {
        "label": "Desklib AI",
        "val": "1.7%",
        "good": true
      },
      {
        "label": "TMR AI",
        "val": "1.8%",
        "good": true
      },
      {
        "label": "ModernBERT AI",
        "val": "1.6%",
        "good": true
      },
      {
        "label": "Stem Echo",
        "val": "0.147",
        "good": true
      },
      {
        "label": "Blind Gemma-4 Judge",
        "val": "9/10/9",
        "good": true
      }
    ],
    "baseText": "This massive tail gap means that a single slow packet can stall an entire microservice, even though most traffic flows smoothly. The root of the problem is not the network itself but the way packets are buffered inside switches.\n\nWhy do packet queues create such long tails?  \n1. **Bursty traffic** – many flows share a single link, so their arrivals cluster together and fill the buffer.  \n2. **Buffer size choices** – designers must balance memory cost against delay; a large buffer absorbs bursts but also lets packets wait longer.  \n3. **Scheduling policies** – traditional FIFO queues treat every packet equally, so a few large or high‑priority packets can block the rest.  \n4. **Traffic mix** – short, latency‑sensitive requests sit alongside long, bulk transfers; without differentiation they compete for the same space.  \n5. **Switch design** – cheap, high‑port‑count switches often lack sophisticated queue management, worsening the tail.\n\n### A simple example\n\nImagine a 10 Gbps link that carries ten 1 Gbps flows. Each flow arrives as a 1400‑byte packet every 10 µs, producing a constant 10 Gbps stream. If a switch buffer can hold 2 MB, the queue can store 1 511 packets. Because the link can only forward 100 packets per 10 µs, the queue empties instantly when all flows are active. However, when a burst occurs—say one extra packet arrives for each flow—the buffer must hold 10 more packets.",
    "grailText": "This ten-thousand‑fold gap forces distributed systems to add numerous mitigations—retries, retransmissions, health checks, redundancy, and fencing—that inflate deployment cost and operational complexity. The root of the long tail is packet loss in host‑to‑switch and switch‑to‑switch queues. Engineers blame three culprits: insufficient buffer memory, flaky hardware, and competing traffic bursts that last 40 µs to 10 ms. Remedies such as jump‑start drop detection or ACK rescheduling treat the symptoms but ignore the underlying cause.\n\nA careful investigation reveals that the crucial metric is the **aggregate amount of burstiness** present at ingress across multiple processors simultaneously, not the peak burst of a single chip. Traditional FIFO/QFQ (Drop‑Tail) queues suffer because a sudden surge on one core overflows its buffer, instantly raising latency for every co‑located TCP flow by several milliseconds and spawning network timeouts. \n\n**Two new algorithms** solve the problem by targeting aggregate burstiness: **PIE (Proportional Integral‑Rate Enhanced) Drop** and **RED (Random Early Detection)**. Unlike Drop‑Tail, PIE and RED never wait for a queue to fill before discarding packets. They keep the per‑core queue well below capacity, keep host‑to‑switch latency steady at ~25 µs, and extend the same discipline to switch‑to‑switch links, slashing egress queuing and preserving bandwidth. The net effect is roughly a ten‑fold reduction in cluster latency—from >10 ms to < 1 ms.\n\nIncidents stemming from packet loss cripple uptime. Outages trace back to microsecond spikes: at the host level to NIC queue overflows or compression failures, at the switch level to poorly designed crossbars."
  }
];

// Verified fine-tuned model (Artaud) + GRAIL transcripts.
window.ARTAUD_SAMPLES = [
  {
    "id": "artaud-notebooks",
    "domain": "Literary Essay",
    "domainTag": "literary",
    "title": "On Keeping Old Notebooks",
    "model": "Artaud (Fine-Tuned Inkling-2-Mini)",
    "mode": "Single-Stream GRAIL (goldilocks, 54.0 tok/s)",
    "baseNote": "Artaud + min_p (T=0.8, min_p=0.05, 51.2 tok/s)",
    "paired": true,
    "baseMetrics": [
      {
        "label": "Words",
        "val": "477"
      },
      {
        "label": "Speed",
        "val": "51.2 tok/s"
      },
      {
        "label": "Mesmer Human",
        "val": "0.0%",
        "good": false
      },
      {
        "label": "Desklib AI",
        "val": "77.2%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "97.8%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "98.7%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.322",
        "good": false
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "450"
      },
      {
        "label": "Speed",
        "val": "54.0 tok/s"
      },
      {
        "label": "Mesmer Human",
        "val": "28.2%",
        "good": true
      },
      {
        "label": "Desklib AI",
        "val": "13.2%",
        "good": true
      },
      {
        "label": "TMR AI",
        "val": "11.4%",
        "good": true
      },
      {
        "label": "ModernBERT AI",
        "val": "1.4%",
        "good": true
      },
      {
        "label": "Stem Echo",
        "val": "0.114",
        "good": true
      }
    ],
    "baseText": "The first thing I do when I sit down to write is look over my shoulder to make sure no one is listening. Then I open the notebook and read what I wrote yesterday, or this morning, or last night, depending on how long it is before the words come. There is a right way to do this. You must read with the mind of a child, a skeptical child, but a child. If you find yourself approaching the text with the mind of a professor, you will find yourself falling into the trap of the essay, the trap of the thesis. You will find yourself thinking, This is what I am going to say. And you will be wrong. You are not going to say it. You are going to say something else. Something that has been waiting for you.\n\nI have kept diaries since I was twenty-three, and although I have thrown away many of them, I have kept some going back to the beginning. In them I can see myself as a young woman, and as a young woman is supposed to be. I can see the things I liked, and the things I didn’t like, and I can see the way I wrote. The handwriting is very hard to read. The words are small and cramped, and the pen scratches a harsh, ugly line across the page. The sentences are all wrong. I can see the things I was thinking, and the things I wasn’t thinking. I can see what I was afraid of, and what I was not afraid of.\n\nSometimes I open one of these notebooks and find myself surprised by what I find inside. The first thing that strikes me is how young I look, how much younger than I am today. The second thing is how much I have changed. I remember thinking that the person who wrote those entries was someone else. But it was me. It is always me.\n\nWhat is it about the past that makes us want to hold on to it? Is it the same thing that makes us want to throw it away?\n\nI think it has to do with the fact that, in the past, we were not yet who we are today. The diaries show us a self that was still forming, and that still had the capacity to surprise us. We are no longer that self, and yet we can still reach back and touch it, like a ghost. The past is not something we can change, but it is something we can visit.\n\nI think the reason I keep diaries is because I am afraid of losing the past. But I also think the reason I keep them is because I am afraid of losing the present. The diaries are a way of making sure that the present does",
    "grailText": "I keep my old notebooks the way some people keep their first marriages: in case they ever need to be reopened. There is a method to this. If you make it a rule, however arbitrary and irrational, to spend fifteen minutes every morning flipping through yesterday’s journal and the previous week’s, you will come to know its contents almost as a lover. Not in an intimate or confessional sense, that would put too fine a point on it. I have found that when you are looking at the same page every day, your feelings about that page change radically and come to mean very little. This is a useful thing. Journal keeping is only hard at first, so anyone who balks is not the sort who makes friends for keeps.\n\nJournal keeping is only hard at first. The early struggles with the pen—with the idea of making marks on the page, of having thoughts that are worth transferring from one mind to another by means of ink and paper—are only the beginning. The real and lasting difficulty comes later. That difficulty is not so much the inarticulateness of one’s own experience, though that is an important factor; the experience itself can no longer be remembered.\n\nThe problem presents itself after a while in the form of an itch, perhaps beginning in the margins. Words start itching on their own. Every so often you find yourself unable to sleep or to concentrate on anything else but the pages, the half-formed impressions that were dumped over the side of your consciousness onto the white page, in a single spasm of self-expression, and now must work their way back. There comes a time, too, when the itch becomes painful; it is no longer a question of wanting to sit down and put pen to paper because you have something on your mind; no, you have something on your mind, and it wants you, insists, commands—you sit down before the keyboard.\n\nI am not one of these. I have tried returning again and again, and the last effort comes near to the wrenching of the world from its orbit and center. But one must get rid of one’s opinions, of one’s passions; one must forget about what has been learned and how one used to feel—in other words, all those things that must be left behind when the past is to be brought to bear upon the present, that can make no use at all, that put only a dark cloud in the way of one’s clear thinking.\n\nThis has been the experience of embarking on a new project after returning from a long vacation, as if the cage had shifted in the night."
  },
  {
    "id": "artaud-self-echo",
    "domain": "ML Systems",
    "domainTag": "systems",
    "title": "The Geometry of Self-Echo in Long-Horizon Generation",
    "model": "Artaud (Fine-Tuned Inkling-2-Mini)",
    "mode": "Single-Stream GRAIL (goldilocks, 54.0 tok/s)",
    "baseNote": "Artaud + min_p (T=0.8, min_p=0.05, 51.4 tok/s)",
    "paired": true,
    "baseMetrics": [
      {
        "label": "Words",
        "val": "457"
      },
      {
        "label": "Speed",
        "val": "51.4 tok/s"
      },
      {
        "label": "Mesmer Human",
        "val": "0.0%",
        "good": false
      },
      {
        "label": "Desklib AI",
        "val": "99.8%",
        "good": false
      },
      {
        "label": "TMR AI",
        "val": "56.2%",
        "good": false
      },
      {
        "label": "ModernBERT AI",
        "val": "99.0%",
        "good": false
      },
      {
        "label": "Stem Echo",
        "val": "0.328",
        "good": false
      }
    ],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "348"
      },
      {
        "label": "Speed",
        "val": "54.0 tok/s"
      },
      {
        "label": "Mesmer Human",
        "val": "0.0%",
        "good": false
      },
      {
        "label": "Desklib AI",
        "val": "0.7%",
        "good": true
      },
      {
        "label": "TMR AI",
        "val": "1.7%",
        "good": true
      },
      {
        "label": "ModernBERT AI",
        "val": "1.5%",
        "good": true
      },
      {
        "label": "Stem Echo",
        "val": "0.222",
        "good": true
      }
    ],
    "baseText": "Autoregressive generation is an echo chamber. Each new token is conditioned on the full preceding sequence, so every choice compounds with all the ones before it. The model is not just writing; it is simultaneously rereading and reinterpreting its own output. When this feedback loop is stable, generation proceeds smoothly. When it is not, the model falls into repetition: phrases resurface with minor variations, the rhythm of what has been written takes over, and generation becomes a slow self-Dadaist loop.\n\nThe repetition is not random. It follows a geometric pattern that can be understood by examining the structure of the self-conditioning process. Each new token is selected from a probability distribution that depends on the entire history of generation. As the sequence grows, the conditioning context becomes increasingly complex, and the model must learn to navigate an ever-widening space of possibilities. When this task becomes too difficult, the model falls back on a simpler strategy: repeating what it has already generated.\n\nThe tendency to repeat is not uniform across the vocabulary. Certain tokens, particularly those that are semantically rich or syntactically complex, are much more likely to trigger repetition than others. When the model encounters these tokens in its conditioning context, it has learned to associate them with a particular mode of generation, one that is more prone to repetition than other modes. As a result, the model generates these tokens in a cyclical manner, using them as anchor points for repeated phrases and rhythms.\n\nThis geometric structure of self-conditioning can be visualized as a manifold embedded in the high-dimensional space of all possible token sequences. Each point on this manifold corresponds to a particular mode of generation, and the model's task is to navigate this space by selecting the next token that maximizes its objective function. When the model encounters a token that it has seen before in its history, it moves to a nearby point on the manifold. When it encounters a novel token, it moves to a more distant point.\n\nWhen the model's navigation of this space becomes unstable, it falls into a repetition loop: a closed path in the manifold that it traverses again and again. Each repetition is slightly different from the last, but the differences are small enough to go unnoticed. The model has learned to recognize the loop and to generate variations on it, which is why the same phrases and rhythms recur throughout the output.\n\nThis structure of self-conditioning also explains why naive approaches to repetition penalties fail. If the penalty is applied uniformly across the vocabulary, it will suppress all modes of generation that involve the repeated tokens, even those that are perfectly acceptable. If the penalty is applied only to the most recent occurrences of the tokens",
    "grailText": "Autoregressive models repeat themselves because repetition is the only stable attractor in their dynamics. The model is a Markov chain over token sequences, and greedy decoding commits to tokens in order; once it has emitted a particular phrase, that phrase becomes part of the conditioning context for every subsequent token. Repetition does not arise from any explicit mechanism in the model architecture, nor from any instruction to repeat, in any reasonable parameter setting the network generates a self-consistent loop. There are two reinforcing mechanisms. Statistical persistence: token frequencies are heavily skewed, common phrases appear in many different training documents, and the model assigns higher probability to continuations that resemble high-frequency patterns in the corpus. Amortized attraction: over the course of training the network has learned to rely on statistical regularities, hence broadly making its outputs predictable and formulaic. Practically, this means repetition is unavoidable at some level and the only meaningful question is its structure.\n\nRepetition penalties in token space do not work on autoregressive text because each penalty is computed against the last occurrence of a token, either the previous repetition within a short window or the most recent instance in the entire generation, giving the gradient the wrong shape. Reducing the probability of a token after its last appearance does not flatten the probability landscape along the subspace that matters, which is the subspace of trajectories the model actually commits to during sampling. You get many of the problem but not all of them. Outputs may still drift into repetitive cycles because the dominant eigenvectors of the model's internal dynamics point toward summary-like phraseology, not the specific tokens penalized. To move the first occurrences the penalty would have to know that the phrase was about to recur, which requires looking ahead, defeating the Markov assumption that the process is valid.\n\nThe consequence is that per-token penalties reshape the output distribution in ways that do not reliably reduce semantic duplication. The interventions produce local alterations that still admit the global loops they were meant to suppress. Evaluating this says a lot about the limitations of standard RLHF."
  },
  {
    "id": "artaud-lounges",
    "domain": "Literary Essay",
    "domainTag": "literary",
    "title": "Airport Lounges (807w Full-Jury Clear)",
    "model": "Artaud (Fine-Tuned Inkling-2-Mini)",
    "mode": "Single-Stream GRAIL (goldilocks)",
    "paired": false,
    "baseNote": "",
    "baseMetrics": [],
    "grailMetrics": [
      {
        "label": "Words",
        "val": "807"
      },
      {
        "label": "Mesmer Human",
        "val": "96.5%",
        "good": true
      },
      {
        "label": "Desklib AI",
        "val": "0.2%",
        "good": true
      },
      {
        "label": "TMR AI",
        "val": "1.7%",
        "good": true
      },
      {
        "label": "ModernBERT AI",
        "val": "2.9%",
        "good": true
      },
      {
        "label": "Stem Echo",
        "val": "0.103",
        "good": true
      }
    ],
    "baseText": "",
    "grailText": "There are worse places to be than airport lounges. They are good places, huge vats of cosmopolitan relaxation. They protect thee from the cruel lottery of arrivals and departures: it is too soon for the momentous adjustment of life after landing, too soon to hate those familiar intimates, too soon for the realization that the trip you were foolish enough to come on was an unmitigated disaster. But, in the lounge, by dint of an official stamp or button, thee is granted temporary neutrality.\n\nIt has always been the notion, down through the generations of travellers, that airport lounges occupy some intermediate region in the American consciousness, some borderland between duty and privilege that they cannot quite name. This answer is both correct and inadequate. The truth is that airport lounges present themselves only in a world in which the compartmentalization of daily experience has become so extreme that fiction is unthinkable without the establishment of interlocking complexes of thrills and terrors. Separate strategies for survival, for acquiring money and status, have become inseparable hobbies, affectations, cults. You must have heard the phrase, this is a Hilton Heads thing, which performs two related functions: on the one hand, it stigmatizes “Hilton Heads” as a type (they are sort of patronizingly defined not to know what’s really going on or, what is the same thing, not to care); on the other, it points out that all those people with money have a hobby (they may be soft, frilly-frilly, so to speak, but, behind the wrinkles, glitz and frills of their defrosted carnation image, the white-collar professionals in soft-drink-bottle pockets lie claws of ice). Department stores and the office are like airport lounges in that, though they may look grand and public-spirited and socially useful and so forth, they are in reality luxury bunkers catering to the temporary needs of truck-drivers and ticket-takers. Airport lounges have that additional feature of strengthening the feeling of, yes, you’re American, you’re alive, which is one of the important symptoms of decay.\n\nA person lounging in an airport lounge is assured of two things: (1) he is in a very advanced country; (2) he is one of the chosen few. For rich people in love with their wealth, state of the art is exclusively technological and contemptuous of the “primitive” forms of entertainment like sleep, sex and conversation. The age-old duty of discovering what is happening outside is replaced by a devotion to finding out what is happening inside. Also, one seldom sees in airport lounges that pride derived from mission that seems to make American service industries wonderful places to work in, like diners, for instance. It is all defensive and snobbish, their whole enclave is built on the tacit assumption that people outside do not really belong.\n\nAirport lounges are specifically linked to the atomization and speed-up of contemporary life. Their sheer scale and elaborate gadgetry bespeak the corruption of the utopian thought of the future, its senseless squandering. Your whole life has no shape, energy or purpose unless it is linked to some recurrent sensation like the acceleration of your Chevrolet in the relentless, death-defying, Prufrock-and-tuxedo frazzle through the Sam Houston exit of the San Francisco Bayshore Freeway, or the steady padding, neck craned, knees knocking, through Terminal B at Dulles, out to the damp, dismal corridors of departure. To think of life as a connected narrative, with beginning and end, is the sign of some underdeveloped fatalism (like the fatalism of the ancestral farms where sons went out to die in wars as their fathers before them had gone out to die in harvests). For maturity, for the healthily traumatic inwardness of the times we live in, all great events must be trivialized (which does not mean to say they must be trifled with). The unbearable heft of historical time must be set aside. A kind of lazzaroni paradise, immanent in every eulogy for dead Tom Wolfe, is nourished by memories of itself on the order of a short-story turn of the screw. There where you dwell in this new era of the hypershort story, tell me, have you dared to dream? Life is a struggle, you must eat and make a living, but there can be no room for the dream anymore. No time—life is so heavy, and so fast. Nothing is to be regretted, nothing, not even the historical, primal credulity that may have once made one believe in manifest destiny, the New Deal, the Peace Movement.\n\nNothing either is to be hoped for. You must put the fires out yourself, deep down, the infernos of poverty and difference, and to polish your chrome bumper with the salt sands of the California coast. If you wish life to have some arc, some dolls’ house perspective, you must aim reverently at its superficialities—at the carnival of every day."
  }
];
