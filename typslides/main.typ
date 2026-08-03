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
]

#slide(title: "Approach", outlined: true)[
  #heading(level: 2, "We explored two approaches for Denomenation Recognition in parallel")
  1. Using Machine Learning
  2. Using Computer Vision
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
