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
  -	#stress[Develop an end-to-end machine learning pipeline for multi-classification.]
  - #stress[Identify denomination of banknote through Machine Learning and Computer Vision.]
  -	#stress[Compare multiple deep learning architectures.]
  -	#stress[Provide explainability using Grad-CAM]
  -	#stress[Deploy a Streamlit dashboard]
]


#title-slide[
  Machine Learning Pipeline
]

#slide(title: "Architecture", outlined: true)[

  #let project_color = rgb("#1A365D") 
  #let accent_color  = rgb("#2B6CB0") 
  #let success_color = rgb("#035bad") 
  #let light_bg      = rgb("#F8FAFC") 

  // --- TOP DIAGRAM ---
  #align(center)[
    #block(fill: light_bg, stroke: 0.5pt + project_color, inset: 12pt, radius: 6pt, width: 100%)[
      #text(weight: "bold", fill: project_color, size: 1em)[PIPELINE ARCHITECTURE STACK]
      #grid(
        columns: (1fr, 2.5fr, 1fr),
        gutter: 10pt,
        align: horizon,
        stack(spacing: 5pt,
          text(size: 7pt, weight: "bold", fill: gray)[INPUT LAYER],
          rect(fill: white, stroke: 1pt + rgb("#BDC3C7"), radius: 3pt, inset: 6pt, width: 100%)[
            #text(size: 7.5pt)[*Raw Imagery* \ Bangladeshi Taka \ (9 Denominations)]
          ],
          rect(fill: white, stroke: 1pt + rgb("#BDC3C7"), radius: 3pt, inset: 6pt, width: 100%)[
            #text(size: 7.5pt)[*Metadata* \ CSV Labels \ Class Weights]
          ],
        ),
        stack(spacing: 5pt,
          text(size: 7pt, weight: "bold", fill: project_color)[CORE REPOSITORY LAYERS (SRC/)],
          rect(fill: project_color, radius: 3pt, inset: 6pt, width: 100%)[
            #text(fill: white, weight: "bold", size: 8pt)[DATA LAYER] \
            #text(fill: white.lighten(40%), size: 7pt)[Albumentations • PyTorch Loaders • Normalization]
          ],
          rect(fill: accent_color, radius: 3pt, inset: 6pt, width: 100%)[
            #text(fill: white, weight: "bold", size: 8pt)[MODEL REGISTRY] \
            #text(fill: white.lighten(40%), size: 7pt)[EfficientNet • MobileNetV3 • Swin Transformer]
          ],
          rect(fill: project_color.lighten(30%), radius: 3pt, inset: 6pt, width: 100%)[
            #text(fill: white, weight: "bold", size: 8pt)[EXECUTION ENGINE] \
            #text(fill: white.lighten(40%), size: 7pt)[Training (AMP) • Metrics • Checkpointing]
          ],
        ),
        stack(spacing: 5pt,
          text(size: 7pt, weight: "bold", fill: success_color)[APPLICATION ENGINES],
          rect(fill: success_color.lighten(90%), stroke: success_color, radius: 3pt, inset: 5pt, width: 100%)[
            #text(size: 7.5pt, weight: "bold")[Inference Engine]
          ],
          rect(fill: success_color.lighten(90%), stroke: success_color, radius: 3pt, inset: 5pt, width: 100%)[
            #text(size: 7.5pt, weight: "bold")[XAI (Grad-CAM)]
          ],
          rect(fill: success_color.lighten(90%), stroke: success_color, radius: 3pt, inset: 5pt, width: 100%)[
            #text(size: 7.5pt, weight: "bold")[CLI / API]
          ],
        )
      )
      #v(0.5em)
      #rect(fill: project_color.lighten(95%), stroke: (dash: "dashed", paint: project_color), radius: 3pt, width: 100%, inset: 6pt)[
        #text(size: 8pt, weight: "bold")[DEPLOYMENT INTERFACE: Streamlit Interactive Dashboard]
      ]
    ]
  ]

  // --- BOTTOM DIAGRAM (Aligned) ---
  #align(center)[
    #block(fill: light_bg, stroke: 0.5pt + project_color, inset: 12pt, radius: 4pt, width: 100%)[
      #text(weight: "bold", fill: project_color, size: 1em)[DASHBOARD WORKFLOW]
      #grid(
        columns: (1fr, 2.5fr, 1fr), // Exactly matching the top grid
        gutter: 10pt,               // Exactly matching the top gutter
        align: horizon,
        
        // Col 1: Step 1 + Arrow
        grid(columns: (1fr, auto), gutter: 10pt, align: horizon,
          stack(spacing: 4pt, 
            rect(fill: gray.lighten(90%), inset: 5pt, radius: 20pt)[#text(font: "Noto Color Emoji")[📷]],
            text(size: 7pt, weight: "bold")[Step 1: Upload]
          ),
          text(project_color, size: 10pt)[▶]
        ),

        // Col 2: ANALYSIS BOX (Matches "Core Repository Layers" width)
        rect(stroke: 0.5pt + accent_color, radius: 3pt, inset: 6pt, width: 100%)[
          #stack(
            dir: ttb,
            spacing: 6pt, 
            text(size: 7pt, weight: "bold", fill: accent_color)[STEP 2-4: SIMULTANEOUS AI ANALYSIS (Multi-Task)],
            grid(
              columns: (1fr, 1fr, 1fr), 
              gutter: 5pt,
              rect(fill: accent_color.lighten(90%), inset: 4pt)[#text(size: 6.5pt)[*Denomination* \ 10, 50, 1000...]],
              rect(fill: accent_color.lighten(90%), inset: 4pt)[#text(size: 6.5pt)[*Authenticity* \ Genuine / Fake]],
              rect(fill: accent_color.lighten(90%), inset: 4pt)[#text(size: 6.5pt)[*Fitness* \ Clean / Torn]]
            )
          )
        ],

        // Col 3: Arrow + Step 5
        grid(columns: (auto, 1fr), gutter: 10pt, align: horizon,
          text(project_color, size: 10pt)[▶],
          stack(spacing: 4pt, 
            rect(fill: project_color, inset: 6pt, radius: 3pt)[#text(white, size: 7pt, weight: "bold")[ANALYTICS]],
            text(size: 7pt, weight: "bold")[Step 5: Reporting]
          )
        )
      )
    ]
  ]
]

#title-slide[Denomination Recognition]

#slide(title: "Approach", outlined: true)[
  #heading(level: 2, "We explored two approaches for Denomination Recognition:")
  1. Using Machine Learning
  2. Using Computer Vision
]

#focus-slide("Machine Learning Approach")

#slide(title: "Dataset Description", outlined: true)[
  #stress("Dataset: ") #link("https://data.mendeley.com/datasets/3cv2sypkkh/1")[A Diverse Image Dataset for Bangladeshi Currency Recognition] \
  
  #stress("Class Distribution (Samples per Note):") \
  #table(
      columns: (auto,) * 10,
      inset: 6pt,
      align: horizon,
      fill: (x, y) => if y == 0 { blue.darken(20%) },
      // Row 1: Headers with white text
      table.header(
        text(fill: white)[*Class*], 
        text(fill: white)[2], 
        text(fill: white)[5], 
        text(fill: white)[10], 
        text(fill: white)[20], 
        text(fill: white)[50], 
        text(fill: white)[100], 
        text(fill: white)[200], 
        text(fill: white)[500], 
        text(fill: white)[1000]
      ),
      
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
    height: 120pt, // Set a fixed height for uniformity
    stroke: 0.6pt + luma(200),
    [
      #set align(left)
      #text(weight: "bold", fill: blue.darken(30%), size: 1.1em)[#title]
      
      // v(1fr) pushes the body to the vertical center of the remaining space
      #v(1fr) 
      #set align(center)
      #body
      #v(1fr) 
    ]
  )

  #align(center)[
    #v(20pt)
    #grid(
      columns: (1fr, 1fr),
      column-gutter: 20pt,
      row-gutter: 20pt,
      
      metric_card([Accuracy & Loss], [
        $"Accuracy" = frac(T P + T N, "Total")$ 
        #v(5pt)
        $"Loss" = -sum y_i log(hat(y)_i)$
      ]),
      
      metric_card([Precision & Recall], [
        $P = frac(T P, T P + F P)$ 
        #v(5pt)
        $R = frac(T P, T P + F N)$
      ]),
      
      metric_card([F1-Score], [
        $F_1 = 2 dot frac(P dot R, P + R)$
      ]),
      
      metric_card([ROC-AUC], [
        $ "AUC" = integral_0^1 T P R(F P R) d(F P R) $
      ])
    )
  ]
]

#slide(title: "Results & Model Comparison", outlined: true)[
  #set text(size: 18pt)
  
  #align(center)[
    #table(
      columns: (1.8fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
      inset: 10pt,
      align: horizon + center,
      stroke: 0.5pt + luma(200),

      // Header row is blue, EfficientNet row is light green
      fill: (x, y) =>
        if y == 0 {
          blue.darken(20%)
        } else if y == 2 {
          green.lighten(90%)
        },

      table.header(
        text(fill: white)[*Model Architecture*],
        text(fill: white)[*Accuracy*],
        text(fill: white)[*Precision*],
        text(fill: white)[*Recall*],
        text(fill: white)[*F1-Score*],
        text(fill: white)[*ROC-AUC*],
        text(fill: white)[*Loss*],
      ),

      // Baseline CNN
      [Baseline CNN],
      [83.42%],
      [0.8111],
      [0.8237],
      [0.8162],
      [0.9830],
      [0.5157],

      // EfficientNet-B0 (Best)
      [*EfficientNet-B0*],
      [*99.90%*],
      [*0.9990*],
      [*0.9992*],
      [*0.9991*],
      [*0.9997*],
      [*0.0074*],

      // MobileNet-V3
      [MobileNet-V3],
      [99.68%],
      [0.9963],
      [0.9970],
      [0.9966],
      [0.9997],
      [0.0210],
    )
  ]

  #v(1em)

  // Fixed the cols call: specified columns as (1fr, 1fr) instead of just 2
  #cols(columns: (1fr, 1fr), gutter: 2em)[
    #stress("Top Performer:") \
    *EfficientNet-B0* achieved the highest accuracy (*99.9%*) and the lowest loss, making it the most suitable choice for denomination recognition.
  ][
    #stress("Inference Efficiency:") \
    *MobileNet-V3* is nearly as accurate as EfficientNet-B0 while also being suitable for edge deployment.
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

#slide(title: "Future Extensions", outlined: true)[
  #set text(size: 24pt)
  
  #v(10pt)
  The project architecture was designed with *extensibility* as a core requirement. Our modular pipeline and dashboard utilize a *Factory Pattern*, making them ready to integrate additiomal modules. We have provided built-in extensibility support for the following two modules:

  1. #stress("Authenticity: ") Classify real and counterfeit banknotes.

  2. #stress("Quality: ") Assess note quality such as torn, folded, and stained. 

  #v(20pt)
]

#focus-slide("Computer Vision Approach")

#title-slide[Comparision of Machine Learning Vs. Computer Vision Techniques]

#slide[

  #v(3em)

  Denomination recognition was tested on a dataset containing 34 images. Both approaches were evaluated on the same hardware (AMD Ryzen 7435HS).

  #set text(size: 18pt)
  
  #align(center)[
    #table(
      columns: (1.5fr, 1.2fr, 1.2fr),
      inset: 10pt,
      align: horizon + center,
      // Removed global stroke to avoid potential conflicts, using default
      fill: (x, y) => if y == 0 { blue.darken(20%) } else if x == 0 { luma(245) },
      
      table.header(
        text(fill: white)[*Metric*], 
        text(fill: white)[*Machine Learning*], 
        text(fill: white)[*Computer Vision*],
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
    - *Cons:* Very high latency (~1.1s).
  ]

  #v(10pt)
  
  // Removed "stroke" argument here as it is not supported by the framed function
  #framed(back-color: orange.lighten(95%))[
    #set text(size: 16pt)
    *Key Trade-off:* The *Machine Learning* approach offers the speed required for edge devices but requires more data to fix misclassifications. The *Computer Vision* pipeline provides institutional-grade accuracy but is limited by processing overhead.
  ]
]

#focus-slide("Thank You")