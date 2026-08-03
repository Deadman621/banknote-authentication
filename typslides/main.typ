#import "@preview/typslides:1.3.4": *

// Project configuration
#show: typslides.with(
  ratio: "16-9",
  theme: "bluey",
  font: "Fira Sans",
  font-size: 20pt,
  link-style: "color",
  show-progress: true,
)

// The front slide is the first slide of your presentation
#front-slide(
  title: "Banknote Authentication",
  subtitle: [An _end-to-end_ machine learning pipeline for banknote analysis],
  authors: "Syed Affan Basit, Momina Rashid, Aleena Shakil",
  info: [#link("https://github.com/Deadman621/banknote-authentication")],
)

// Custom outline
#table-of-contents()

// Title slides create new sections
#title-slide[
  Problem Description
]

#slide(title: "Statement of the Problem", outlined: true)[
  #framed[
    Central banks are responsible for maintaining the integrity and quality of currency in circulation. Modern cash processing relies increasingly on computer vision for denomination recognition, note fitness assessment and counterfeit screening. This internship project aims to build a research-oriented proof of concept using only open-source datasets. The system should recognize currency denominations, classify note condition, identify suspicious/counterfeit-like notes, explain model predictions and present results through a dashboard. The prototype should be designed so that it can later be adapted to institutional datasets.
  ]
]

#slide(title: "Project Objectives", outlined: true)[
  -	Develop an end-to-end computer vision pipeline for banknote analysis.
  -	Recognize banknote denominations using deep learning.
  -	Assess note quality (clean, folded, torn, stained, unfit).
  -	Implement authenticity/suspicious note classification where supported by datasets.
  -	Compare multiple deep learning architectures.
  -	Provide explainability using Grad-CAM.
  -	Deploy a Streamlit dashboard.

  *_Note:_* All objectives were not achieved due to the lack of data
]

#slide(title: "Approach", outlined: true)[
  #heading(level: 2, "We explored two approaches for Denomenation Recognition:")
  1. Using Machine Learning
  2. Using Computer Vision
]

#title-slide[
  Machine Learning
]

#blank-slide[
  // --- Global Styles ---
  #set text(size: 12pt, fill: rgb("#1E293B"))
  #set align(center)
  #set par(leading: 0.65em) // Professional line spacing

  // --- Design Constants ---
  #let color-primary = rgb("#4F46E5") // Indigo
  #let color-secondary = rgb("#10B981") // Emerald
  #let color-muted = rgb("#64748B")
  #let shadow-style = (fill: white, stroke: 0.3pt + gray.lighten(70%), radius: 8pt)

  // --- Refined Architecture Node ---
  #let node(title, subtitle, icon, body, color: blue) = block(
    ..shadow-style,
    width: 100%,
    stack(
      block(
        fill: color.lighten(96%),
        width: 100%,
        inset: (x: 10pt, y: 10pt),
        radius: (top: 8pt),
        stroke: (bottom: 1.5pt + color.lighten(80%)),
        grid(
          columns: (1fr, auto),
          align: horizon,
          [
            #text(size: 8pt, weight: "bold", fill: color.darken(20%), tracking: 0.8pt)[#upper(subtitle)] \
            #v(-2pt)
            #text(size: 13.5pt, weight: "bold", fill: rgb("#0F172A"))[#title]
          ],
          text(size: 20pt)[#icon]
        )
      ),
      block(
        inset: (x: 12pt, y: 14pt),
        align(left)[
          #set text(size: 9.5pt)
          #body
        ]
      )
    )
  )

  // --- Header Section ---
  #pad(bottom: 12pt)[
    #text(size: 28pt, weight: "bold", fill: rgb("#0F172A"), tracking: -0.5pt)[System Architecture & Data Flow]
    #v(-4pt)
    #text(size: 11.5pt, fill: color-muted, style: "italic")[An Extensible Multi-Task Learning Pipeline for Banknote Authentication]
    #v(4pt)
    #line(length: 15%, stroke: 2.5pt + color-primary)
  ]

  // --- Architecture Flow ---
  #grid(
    columns: (1fr, 0.04fr, 1fr, 0.04fr, 1.15fr, 0.04fr, 1fr),
    gutter: 4pt,
    align: top,

    // Node 1: Infrastructure
    node(
      "Infrastructure", "Orchestration", "⚙️",
      color: gray,
      [
        - *Reproducibility:* Docker-based env with `pyproject` isolation.
        - *Config Engine:* Tiered `YAML` for models, trainers, and data.
        - *Exp Tracking:* Automated logs and versioned artifacts.
      ]
    ),
    align(horizon)[#text(fill: color-primary.lighten(60%), size: 18pt)[→]],

    // Node 2: Vision Pipeline
    node(
      "Vision Engine", "Preprocessing", "📷",
      color: color-primary,
      [
        - *Scanning:* Note boundary detection & segmentation.
        - *Geometry:* Automated perspective warping and canonical scaling.
        - *Augmentation:* Pipeline-integrated noise/color transforms.
      ]
    ),
    align(horizon)[#text(fill: color-primary.lighten(60%), size: 18pt)[→]],

    // Node 3: Multi-Task Core
    node(
      "Neural Stack", "Core Modeling", "🧠",
      color: color-secondary,
      [
        - *Backbones:* Swin-T, ViT, and EfficientNet via `Registry`.
        - *Task Heads:* Parallel Authenticity, Denom, & Quality modules.
        - *Training:* AMP support and stateful Checkpoint IO.
      ]
    ),
    align(horizon)[#text(fill: color-primary.lighten(60%), size: 18pt)[→]],

    // Node 4: Insight Suite
    node(
      "Deployment", "Analytics & UX", "📊",
      color: purple,
      [
        - *Explainability:* Grad-CAM visual heatmaps via PyTorch Hooks.
        - *Interface:* Streamlit Dashboard for real-time inference.
        - *Reporting:* Comprehensive metric summaries and PDF exports.
      ]
    )
  )

  // --- Technical Summary Footer ---
  #block(
    width: 100%,
    stroke: (left: 4pt + color-primary),
    fill: rgb("#F8FAFC"),
    inset: 15pt,
    radius: 4pt,
    grid(
      columns: (1fr, 1fr, 1fr),
      gutter: 25pt,
      align: left,
      [
        #text(weight: "bold", fill: color-primary, size: 11pt)[Modularity] \
        #v(-4pt)
        #text(size: 9pt)[Uses a *Factory Pattern* and *Module Registry* to decouple model backbones from task-specific classification logic.]
      ],
      [
        #text(weight: "bold", fill: color-primary, size: 11pt)[Precision] \
        #v(-4pt)
        #text(size: 9pt)[The *Scanner module* uses geometric perspective correction to normalize raw photos into high-fidelity inputs.]
      ],
      [
        #text(weight: "bold", fill: color-primary, size: 11pt)[Transparency] \
        #v(-4pt)
        #text(size: 9pt)[*Inference Hooks* capture internal activation maps, providing visual Grad-CAM evidence for every counterfeit prediction.]
      ]
    )
  )
]

#focus-slide("Denomination Recognition")

#slide(title: "Dataset Description", outlined: true)[
  #stress("Dataset: ") #link("https://data.mendeley.com/datasets/3cv2sypkkh/1")[A Diverse Image Dataset for Bangladeshi Currency Recognition] \
  
  #stress("Class Distribution (Samples per Note):") \
  #table(
      columns: (auto,) * 10,
      inset: 6pt,
      align: horizon,
      // Row 1: Currency values in ascending order
      [*Class*], [2], [5], [10], [20], [50], [100], [200], [500], [1000],
      
      // Row 2: Corresponding sample counts
      [*Samples*], [445], [660], [419], [480], [416], [565], [423], [1243], [422]
  )

  #v(5pt)
  #stress("Imbalance Metric:") \
  - *Imbalance Ratio (IR):* #h(5pt) #grayed([$N_(max) / N_(min) = 1243 / 416 approx$ *2.99 : 1*])
  - *Status:* Moderate Imbalance (Majority class "500" is ~3x larger than minority class "50").
]


#slide(title: "Methodology", outlined: true)[
  #stress("Model Selection: ") Machine learning models were selected on the basis of low computational requirements and fast training:
  #set enum(indent: 1em)
  1. Baseline CNN
  2. EfficientNetB0
  3. MobileNetV3 

  #v(5pt)
  #stress("Hyperparameters: ") All models were trained under identical conditions:

  #set text(size: 18pt) // Slightly smaller text to fit all parameters comfortably
  #grid(
    columns: (1fr, 1fr),
    gutter: 15pt,
    [
      - *Optimizer:* AdamW
      - *Learning Rate:* $3 times 10^(-4)$
      - *Weight Decay:* $1 times 10^(-4)$
      - *Batch Size:* 32
      - *Image Size:* $224 times 224$
      - *Loss Function:* Cross Entropy
    ],
    [
      - *Scheduler:* Cosine Annealing ($T_"max"=50$)
      - *Epochs:* 50
      - *Early Stopping:* Patience 10
      - *Mixed Precision:* Enabled (FP16)
      - *Gradient Clipping:* 1.0
      - *Random Seed:* 42
    ]
  )

  #v(2em)
  #stress("Dataset Split (80:20):")
    - *Training:* 80% | *Validation:* 20%
    - Randomly shuffled via `torch.Generator` for deterministic results across models.

  #v(10pt)
    #stress("Preprocessing Pipeline:") A camscanner-like preprocessing was performed to standardize the banknote image, and remove unnecessary information.
    - *Boundary Detection:* Detect the boundary of banknote
    - *Perspective Correction:* Correct the alignment of the banknote.
    - *Standardization:* Background removal and resizing to $224 times 224$ pixels.
    
    _Note: Implementation reused from Computer Vision Module. Additional details later in this presentation._
  
  #v(5pt)
    #stress("Training Environment:")
    - *Software:* Fully reproducible containerized *Docker* environment on *Linux*.
    - *Hardware:* NVIDIA RTX 4060 Laptop GPU (*8 GB VRAM*).
    - *Efficiency:* Pinned memory and 4 worker processes for optimized data loading.

  #v(5pt)
  #text(size: 28pt, weight: "bold")[Evaluation Metrics]
  
  #let metric_card(title, body) = block(
    fill: luma(245),
    inset: 15pt,
    radius: 10pt,
    width: 100%,
    stroke: 0.6pt + luma(200),
    [
      #set align(left)
      #text(weight: "bold", fill: blue.darken(30%), size: 1.1em)[#title]
      #v(8pt)
      #set align(center)
      #body
    ]
  )

  #align(center)[
    #v(20pt)
    #grid(
      columns: (1fr, 1fr),
      column-gutter: 20pt,
      row-gutter: 20pt,
      
      metric_card([Accuracy & Loss], [
        $"A" = frac(T P + T N, "Total")$ 
        #v(5pt)
        $"Loss" = -sum y_i log(hat(y)_i)$
      ]),
      
      metric_card([Precision & Recall], [
        $P = frac(T P, T P + F P)$ 
        #v(5pt)
        $R = frac(T P, T P + F N)$
      ]),
      
      metric_card([F1-Score], [
        #v(10pt)
        $F_1 = 2 dot frac(P dot R, P + R)$
        #v(10pt)
      ]),
      
      metric_card([ROC-AUC], [
        $ "AUC" = integral_0^1 T P R(F P R) d(F P R) $
        #set text(size: 14pt, fill: gray.darken(50%))
      ])
    )
  ]
]

#slide(title: "Results & Model Comparison", outlined: true)[
  #set text(size: 18pt)
  
  #align(center)[
    #table(
      columns: (1.5fr, 1fr, 1fr, 1fr, 1fr),
      inset: 10pt,
      align: horizon + center,
      stroke: 0.5pt + luma(200),
      // Header row is blue, EfficientNet row is light green
      fill: (x, y) => if y == 0 { blue.darken(20%) } else if y == 2 { green.lighten(90%) },
      
      // Header row (using text white to contrast with dark blue fill)
      table.header(
        [*Model Architecture*], [*Accuracy*], [*F1-Score*], [*ROC-AUC*], [*Loss*],
      ),
      
      // Row 1: CNN
      [Baseline CNN], [83.42%], [0.8162], [0.9829], [0.5157],
      
      // Row 2: EfficientNet (Best - Row 2 in index)
      [*EfficientNet-B0*], [*99.90%*], [*0.9991*], [*0.9997*], [*0.0073*],
      
      // Row 3: MobileNet
      [MobileNet-V3], [99.68%], [0.9966], [0.9997], [0.0210],
    )
  ]

  #v(1em)

  // Fixed the cols call: specified columns as (1fr, 1fr) instead of just 2
  #cols(columns: (1fr, 1fr), gutter: 2em)[
    #stress("Top Performer:") \
    *EfficientNet-B0* achieved the highest accuracy (*99.9%*) and the lowest loss, making it the most robust choice for high-precision tasks.
  ][
    #stress("Inference Efficiency:") \
    *MobileNet-V3* reached near-identical ROC-AUC. It is the recommended model for real-time edge deployment (e.g., mobile apps).
  ]

  #v(10pt)
  #framed(back-color: blue.lighten(95%))[
    #set text(size: 16pt)
    *Final Observation:* The near-perfect ROC-AUC across all models suggests that the preprocessing pipeline (Boundary Detection & Perspective Correction) effectively simplified the classification task.
  ]
]

#slide(title: "Robustness Analysis", outlined: true)[
  #set text(size: 16pt)
  
  // Load the JSON results
  #let results = json("../tests/robustness/gradcam/results.json")
  
  // Define a helper function to create each mini-card
  #let robustness_item(idx) = {
    let key = str(idx) + ".png"
    let data = results.at(key).denomination
    let conf = calc.round(data.confidence * 100, digits: 2)
    let is_correct = (data.label == "500")
    
    // Determine color based on performance
    let status_color = if not is_correct { red } else if conf < 60 { orange } else { green.darken(20%) }

    // The actual card content
    block(stroke: 0.5pt + luma(200), radius: 6pt, inset: 8pt, fill: white, width: 100%)[
      #set align(center)
      #text(size: 13pt, weight: "bold")[#if idx == 0 [Original (500)] else [Masked Test #idx]]
      
      #v(4pt)
      #grid(
        columns: (1fr, 1fr),
        gutter: 4pt,
        image("../tests/robustness/images/" + str(idx) + ".png", width: 100%),
        image("../tests/robustness/gradcam/" + str(idx) + ".png", width: 100%)
      )
      
      #v(4pt)
      #text(size: 12pt, fill: status_color, weight: "bold")[
        Pred: #data.label (#conf%)
      ]
    ]
  }

  // Top Caption
  #text(size: 18pt)[
      The model demonstrates *high feature redundancy*. Even with primary markers masked (Tests 1-4), confidence remains high as the network shifts focus to secondary texture patterns, suggesting model can perform well on partial banknote images.
  ]
  
  #v(5pt)

  // 3x2 Grid for the 6 test cases
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 12pt,
    row-gutter: 12pt,
    robustness_item(0),
    robustness_item(1),
    robustness_item(2),
    robustness_item(3),
    robustness_item(4),
    robustness_item(5),
  )

  #v(10pt)
]

#focus-slide[
  #set align(center)
  
  // Header
  #text(size: 35pt, weight: "bold", fill: white)[Future Scope: Modules B & C]
  
  #v(20pt)
  #line(length: 60%, stroke: 2pt + white.darken(20%))
  #v(20pt)

  // Combined Status Box
  #rect(
    fill: white.lighten(95%),
    inset: 25pt,
    radius: 8pt,
    width: 90%
  )[
    #set text(fill: blue.darken(50%), size: 22pt, weight: "regular")
    #set align(left)
    
    #grid(
      columns: (1fr, 1fr),
      column-gutter: 30pt,
      [
        #text(weight: "bold", fill: blue.darken(80%))[Module B: Authenticity] \
        #v(5pt)
        #text(size: 18pt)[Requires verified counterfeit samples for robust feature extraction.]
      ],
      [
        #text(weight: "bold", fill: blue.darken(80%))[Module C: Quality] \
        #v(5pt)
        #text(size: 18pt)[Requires standardized fitness-graded datasets (unfit, torn, stained).]
      ]
    )
    
    #v(20pt)
    #line(length: 100%, stroke: 0.5pt + gray)
    #v(10pt)
    
    #set align(center)
    #text(size: 20pt, weight: "bold", fill: red.darken(20%))[Status: Deferred due to External Data Constraints] \
    #text(size: 16pt, fill: gray.darken(50%), weight: "light")[
      Unavailability of verified institutional datasets precluded training and validation.
    ]
  ]
]

#title-slide[Comparision of Machine Learning Vs. Computer Vision Techniques]

#slide[

  #v(3em)

  Denomination recognition was testing on the same test dataset containing 34 images. Both techniques were evaluated on the same hardware (AMD Ryzen 7435HS).

  #set text(size: 18pt)
  
  #align(center)[
    #table(
      columns: (1.5fr, 1.2fr, 1.2fr),
      inset: 10pt,
      align: horizon + center,
      // Removed global stroke to avoid potential conflicts, using default
      fill: (x, y) => if y == 0 { blue.darken(20%) } else if x == 0 { luma(245) },
      
      table.header(
        [*Metric*], [*Machine Learning*], [*Computer Vision*],
      ),
      
      [Accuracy], [88.24%], [*100.0%*],
      [Mean Latency (CPU)], [*63.01 ms*], [1086.58 ms],
      [Speed Factor], [*16x Faster*], [Computationally Heavy],
      [Confidence Profile], [High (even if wrong)], [Reliable Metrics],
      [Failure Rate], [4 / 34 images], [*0 / 34 images*],
      [Primary Overhead], [Inference Only], [Patch Pipeline (~1s)],
    )
  ]

  #v(7em)

  #cols(columns: (1fr, 1fr), gutter: 2em)[
    #stress("Machine Learning Analysis:") \
    - *Pros:* Extremely fast, suitable for real-time mobile deployment.
    - *Cons:* Struggled with high-value notes (1000 BDT). High "false confidence" in errors (avg. 85.8%).
  ][
    #stress("Computer Vision Analysis:") \
    - *Pros:* Perfect accuracy across all denominations. Highly robust to layout variations.
    - *Cons:* Very high latency (~1.1s) due to the patch-processing pipeline overhead.
  ]

  #v(10pt)
  
  // Removed "stroke" argument here as it is not supported by the framed function
  #framed(back-color: orange.lighten(95%))[
    #set text(size: 16pt)
    *Key Trade-off:* The *Machine Learning* approach offers the speed required for edge devices but requires more data to fix misclassifications. The *Computer Vision* pipeline provides institutional-grade accuracy but is limited by processing overhead.
  ]
]

// A simple slide
#slide[
  - This is a simple `slide` with no title.
  - #stress("Bold and coloured") text by using `#stress(text)`.
  - Sample link: #link("typst.app").
    - Link styling using `link-style`: `"color"`, `"underline"`, `"both"`
  - Font selection using `font: "Fira Sans"`, `size: 21pt`.

  #framed[This text has been written using `#framed(text)`. The background color of the box is customisable.]

  #framed(title: "Frame with title")[This text has been written using `#framed(title:"Frame with title")[text]`.]
]

// Focus slide
#focus-slide[
  This is an auto-resized _focus slide_.
]

// Blank slide
#blank-slide[
  - This is a `#blank-slide`.

  - Available #stress[themes]#footnote[Use them as *color* functions! e.g., `#reddy("your text")`]:

  #framed(back-color: white)[
    #bluey("bluey"), #reddy("reddy"), #greeny("greeny"), #yelly("yelly"), #purply("purply"), #dusky("dusky"), darky.
  ]

  ```typst
  #show: typslides.with(
    ratio: "16-9",
    theme: "bluey",
    ...
  )
  ```

  - Or just use *your own theme color*:
    - `theme: rgb("30500B")`
]

// Slide with title
#slide(title: "Outlined slide", outlined: true)[
  - Check out the *progress bar* at the bottom of the slide.

    #h(1cm) `show-progress: true`

  - Outline slides with `outlined: true`.

  #grayed([This is a `#grayed` text. Useful for equations.])
  #grayed($ P_t = alpha - 1 / (sqrt(x) + f(y)) $)


]

// Columns
#slide(title: "Columns")[

  #cols(columns: (2fr, 1fr, 2fr), gutter: 2em)[
    #grayed[Columns can be included using `#cols[...][...]`]
  ][
    #grayed[And this is]
  ][
    #grayed[an example.]
  ]

  - Custom spacing: `#cols(columns: (2fr, 1fr, 2fr), gutter: 2em)[...]`

  - Sample references: @typst, @typslides.
    - Add a #stress[bibliography slide]...

    1. `#let bib = bibliography("you_bibliography_file.bib")`
    2. `#bibliography-slide(bib)`
]



// Bibliography
#let bib = bibliography("bibliography.bib")
#bibliography-slide(bib)
