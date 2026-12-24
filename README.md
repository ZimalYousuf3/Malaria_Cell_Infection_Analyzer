# Malaria Cell Infection Analyzer

![Python](https://img.shields.io/badge/Python-3.x-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-image%20processing-green)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-orange)
![No ML](https://img.shields.io/badge/Machine%20Learning-none-lightgrey)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZimalYousuf3/Malaria_Cell_Infection_Analyzer/blob/main/Malaria_Cell_Infection_Analyzer.ipynb)

A Python and OpenCV tool that processes many blood cell images, finds the dark purple parasite spots in each cell, counts them, calculates the infected area percentage, and compares **Parasitized** and **Uninfected** cells with tables and charts.

Built as the semester project for the **Digital Image Processing Lab (CS345)**, using classic image processing only. There is no machine learning or deep learning in this project.

> **Disclaimer:** This is an educational image processing tool. It is **NOT** a medical diagnosis system. Results are not perfect, because staining colors vary between images, and the thresholds were chosen manually.

---

## Table of Contents

1. [Overview](#overview)
2. [Sample Output](#sample-output)
3. [Dataset](#dataset)
4. [Processing Pipeline](#processing-pipeline)
5. [Parameters and Tuning](#parameters-and-tuning)
6. [Results](#results)
7. [Simple Accuracy Check](#simple-accuracy-check)
8. [DIP Lab Concepts Covered](#dip-lab-concepts-covered)
9. [Tech Stack](#tech-stack)
10. [Project Structure](#project-structure)
11. [How to Run](#how-to-run)
12. [Limitations](#limitations)
13. [Future Work](#future-work)
14. [Author](#author)

---

## Overview

Malaria is diagnosed by examining blood cells under a microscope. Checking cells by eye is slow, and results can change from one person to another. This project shows how basic image processing can automate a small part of that idea.

For every cell image, the tool:

1. Prepares the image (resize, grayscale, contrast, noise removal, sharpening).
2. Finds the dark purple parasite spots using an HSV color range.
3. Finds the cell area using Otsu thresholding.
4. Cleans both masks with morphological opening and closing.
5. Counts the spots and calculates how much of the cell they cover.

```
Infected area % = (purple spot pixels / total cell pixels) x 100
```

The whole pipeline is packed into one function, `analyze_cell(image_path)`, which returns the spot count, the infected area percentage, and the intermediate images. The same function is then run on 150 random images.

---

## Sample Output

**Pipeline output for one cell** (Original, Enhanced, Purple mask, Cleaned mask, Spots marked). Green outlines show the counted spots and blue lines show the Canny edges.

![Pipeline output for one cell](images/one_cell_panel.png)

**Average spots and infected area per class (75 images each)**

![Bar chart of results](images/bar_chart.png)

**Sample Parasitized cells, including one missed cell**

![Sample Parasitized cells](images/sample_parasitized.png)

---

## Dataset

| | |
|---|---|
| **Name** | Cell Images for Detecting Malaria |
| **Author on Kaggle** | iarunava |
| **Link** | https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria |
| **Total images** | 27,558 |
| **Classes** | `Parasitized` (13,779) and `Uninfected` (13,779) |
| **Image type** | One small, cropped blood cell per image (sizes are not all the same) |

**Images used in this project:** 150 random cells, **75 from each class**, chosen with a fixed random seed (`random.seed(42)`), so the experiment can be repeated. All images are resized to **128 x 128**. The full dataset was not used because it is too heavy for Colab and not needed for this project.

The dataset is downloaded inside the notebook with `kagglehub`:

```python
import kagglehub
path = kagglehub.dataset_download("iarunava/cell-images-for-detecting-malaria")
```

---

## Processing Pipeline

Every image goes through the same steps inside `analyze_cell()`.

| Step | What it does | OpenCV / NumPy functions | Lab topic |
|---|---|---|---|
| 1 | Read the image, resize to 128 x 128, convert to grayscale | `cv2.imread`, `cv2.resize`, `cv2.cvtColor` | Basics, geometric transformations, color models |
| 2 | Contrast stretching using the 2nd and 98th percentile of the cell pixels | `np.percentile` | Histogram processing |
| 3 | Noise removal with a 3 x 3 median filter | `cv2.medianBlur` | Image smoothing |
| 4 | Sharpening with unsharp masking (1.5 x smooth - 0.5 x blurred) | `cv2.GaussianBlur`, `cv2.addWeighted` | Image sharpening |
| 5 | Purple spot mask from the resized **color** image using an HSV range | `cv2.cvtColor`, `cv2.inRange` | Color image processing |
| 6 | Cell area mask using Otsu's threshold, plus the purple pixels | `cv2.threshold`, `cv2.bitwise_or` | Thresholding and segmentation |
| 7 | Clean the masks with opening and closing | `cv2.getStructuringElement`, `cv2.morphologyEx` | Morphological operations |
| 8 | Count the spots (ignore blobs under 10 pixels) and calculate the area % | `cv2.connectedComponentsWithStats`, `cv2.countNonZero` | Counting objects |
| 9 | Outline the cell and the spots | `cv2.Canny`, `cv2.findContours`, `cv2.drawContours` | Edge detection |

### Why some choices were made

- **HSV instead of RGB:** Hue separates the color (purple) from the brightness, so one color range works better than three separate RGB limits.
- **Purple mask on the original color image:** the HSV range was tuned on the original colors. Contrast enhancement would shift them, so the enhanced image is used only for Otsu, Canny and display.
- **Percentiles instead of min and max:** a few very dark pixels (the blurred cell border) would otherwise control the stretch. Percentiles ignore the extreme 2% on each side. The cost is some clipping.
- **Median filter with a small 3 x 3 window:** it removes small noise but keeps edges, and a small window does not erase tiny parasite spots.
- **Unsharp masking instead of Laplacian sharpening:** the Laplacian result made the whole cell body grainy and created a bright halo at the border. Unsharp masking gave cleaner edges.
- **Otsu plus `bitwise_or`:** the dark parasite falls below Otsu's threshold, so it is treated as background and leaves a hole in the cell mask. OR-ing the purple mask fills that hole, so the cell area is correct.
- **Different kernel sizes in morphology:** 3 x 3 for the purple mask (spots are tiny and a bigger kernel could erase them), 5 x 5 opening and 9 x 9 closing for the cell mask (the hole near the parasite was too big for 5 x 5).

### Comparisons done in the notebook

- Power law, histogram equalization and contrast stretching on the same cell, with histograms
- Gaussian filter vs median filter on salt and pepper noise and on Gaussian noise
- Laplacian sharpening vs unsharp masking
- Canny edge detection with two threshold pairs

---

## Parameters and Tuning

| Parameter | Value |
|---|---|
| Image size | 128 x 128 |
| Purple range (HSV) | lower `[125, 140, 40]`, upper `[170, 255, 255]` |
| Median filter | 3 x 3 |
| Unsharp mask | `1.5 * smooth - 0.5 * blurred` (Gaussian 5 x 5) |
| Morphology (purple mask) | opening and closing, 3 x 3 |
| Morphology (cell mask) | opening 5 x 5, closing 9 x 9 |
| Minimum spot size | 10 pixels |
| Canny thresholds | 100 and 200 |

The purple range was tuned by testing on sample images, not guessed:

- **Saturation lower limit:** values 80, 100, 120 and 140 were tested on 60 random cells. A value of 140 gave no false alarms on healthy cells, so it was kept.
- **Value upper limit:** testing on random cells found an infected cell with no detection. Printing the HSV values of its spot showed a brightness above the original limit of 170. Raising the limit to 255 reduced the missed Parasitized cells from **24 to 8**, with only one extra false alarm (2 to 3).

---

## Results

The same function was run on 150 random images (75 per class) with no image skipped. Results for every image are saved in `malaria_results.csv`.

| Class | Images | Average spots | Average infected area % | Cells with 0 spots |
|---|---|---|---|---|
| Uninfected | 75 | 0.07 | 0.03 | 72 |
| Parasitized | 75 | 1.21 | 1.31 | 8 |

Parasitized cells score clearly higher than Uninfected cells in both the spot count and the infected area. 72 of 75 healthy cells had no spots, and 67 of 75 infected cells had at least one spot.

### Output files

| File | Content |
|---|---|
| `malaria_results.csv` | One row per image: `filename`, `class`, `spots`, `area_percent`, `purple_pixels`, `cell_pixels` |
| `malaria_summary.csv` | The class summary table shown above |

---

## Simple Accuracy Check

As an optional check, a simple rule was compared with the dataset labels: *if the infected area is above a threshold, the cell is Parasitized*.

| Area threshold % | Parasitized found | Uninfected correct | False alarms | Missed | Accuracy % |
|---|---|---|---|---|---|
| 0 (any spot found) | 67 | 72 | 3 | 8 | **92.7** |
| 0.05 | 67 | 72 | 3 | 8 | 92.7 |
| 0.10 | 67 | 72 | 3 | 8 | 92.7 |
| 0.20 | 66 | 72 | 3 | 9 | 92.0 |
| 0.50 | 54 | 74 | 1 | 21 | 85.3 |
| 1.00 | 38 | 74 | 1 | 37 | 74.7 |

**What this shows:** the simple rule "any spot found means Parasitized" matched the dataset label for 139 of 150 images (92.7%). The spot count worked better than the area size, because small real parasites cover a small area, and a higher threshold throws them away.

**Important:** the thresholds were tuned on the same 150 images, so this accuracy is only an estimate and may be optimistic.

---

## DIP Lab Concepts Covered

| Week | Topic | Used in the project |
|---|---|---|
| 1 | Python and OpenCV basics | Reading images, shape and dtype checks, grayscale |
| 2 | Pixel operations and color models | Channels, BGR to RGB, HSV |
| 3 | Intensity transformations | Power law (gamma) comparison |
| 4 | Histogram processing | Histograms, equalization, contrast stretching |
| 5 | Image smoothing | Gaussian and median filters |
| 6 | Image sharpening | Laplacian and unsharp masking |
| 8 | Geometric transformations | Resizing to 128 x 128 |
| 9 | Edge detection | Canny edges |
| 10 | Thresholding and segmentation | Otsu threshold for the cell area |
| 11 | Morphological operations | Opening and closing |
| 12 | Color image processing | HSV color extraction of the purple spots |
| 15 | Counting objects | Connected components for spot counting |

---

## Tech Stack

| Tool | Used for |
|---|---|
| Python | Main language |
| OpenCV | Color conversion, filters, thresholds, morphology, edges |
| NumPy | Pixel math and percentiles |
| Matplotlib | Image panels and bar charts |
| pandas | Results table and CSV files |
| Google Colab | Notebook environment |
| kagglehub | Dataset download |

---

## Project Structure

```
Malaria_Cell_Infection_Analyzer/
├── Malaria_Cell_Infection_Analyzer.ipynb   # main notebook with all code and outputs
├── malaria_results.csv                     # result of every one of the 150 images
├── malaria_summary.csv                     # class summary table
├── images/                                 # screenshots used in this README
│   ├── one_cell_panel.png
│   ├── bar_chart.png
│   └── sample_parasitized.png
├── .gitignore
└── README.md
```

### Notebook sections

1. Imports and dataset download
2. Check the data and view sample images
3. HSV color analysis and purple range
4. Pipeline on one image, step by step
5. `analyze_cell()` function and panel function
6. Run on 150 images, results table, bar chart
7. Sample image panels
8. Simple accuracy check
9. Conclusion and limitations

---

## How to Run

### Option 1: Google Colab (recommended)

1. Click the **Open In Colab** badge at the top of this page.
2. Choose **Runtime, then Run all**.
3. The dataset is downloaded automatically with `kagglehub`. The full run takes about a minute.

### Option 2: Locally

The notebook was written for Google Colab, and it uses `cv2_imshow` from `google.colab.patches` in some cells. To run it locally, replace those calls with `plt.imshow`.

```bash
pip install opencv-python numpy matplotlib pandas kagglehub
jupyter notebook Malaria_Cell_Infection_Analyzer.ipynb
```

### Using the function on one image

```python
res = analyze_cell("path/to/cell_image.png")

print(res["spots"])          # number of spots
print(res["area"])           # infected area %
show_panel(res)              # Original | Enhanced | Purple mask | Cleaned mask | Spots marked
```

---

## Limitations

- This is an educational tool and **not** a medical diagnosis system.
- The thresholds (HSV purple range and minimum spot size) were chosen manually.
- The thresholds were tuned and tested on the same 150 images, so the results may be a little optimistic.
- Staining color varies between images. 8 of 75 Parasitized cells were missed, mostly because their parasites are pale or fall outside the purple range.
- 3 of 75 Uninfected cells were flagged because of tiny purple marks or edge artifacts.
- The purple mask finds only the dark core of a parasite, so the infected area is underestimated for ring shaped parasites.
- Cells have different sizes and are all resized to 128 x 128, so the area percentage is only roughly comparable between cells.

---

## Future Work

- Use separate image sets for tuning and testing.
- Normalize the stain color before thresholding, or use another color space such as Lab.
- Use adaptive thresholds for each image.
- Test on more images, and compare with a machine learning classifier.

---

## Author

**Zimal Yousuf**
BSCS, 3rd Semester | CS345 Digital Image Processing Lab

- GitHub: [ZimalYousuf3](https://github.com/ZimalYousuf3)
- Email: zimalyousuf0301@gmail.com

---

## Acknowledgements

- Dataset: *Cell Images for Detecting Malaria* by iarunava on Kaggle
- [OpenCV documentation](https://docs.opencv.org/)
