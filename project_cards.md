### **Epic 1: Data Collection & Setup**

This phase covers getting your tools ready, collecting the raw data for both training and testing, and organizing it.

**Card 1.1**
* **Title:** `[Data Collection] 1.1: Setup & Configure Sensor Logger App`
* **Description:** Install and configure the Sensor Logger app on your smartphone to ensure it's capturing the correct data at the right frequency.
* **Tasks:**
    * Download and install "Sensor Logger" from the app store.
    * Grant the app permissions for motion sensors and file storage.
    * Locate and enable the "Accelerometer (uncalibrated)" and "Gyroscope (uncalibrated)" sensors.
    * In settings, set the sampling rate to 50 Hz (or 100 Hz, but be consistent).
    * Configure the output format to CSV (or JSON) as required.
    * Perform a 5-second test recording, locate the file on your phone, and confirm it contains timestamp, `accel_x/y/z`, and `gyro_x/y/z` columns.

**Card 1.2**
* **Title:** `[Data Collection] 1.2: Record Initial Training & Validation Dataset`
* **Description:** Collect the main dataset that will be used for feature extraction and training the HMM. Aim for ~50 total samples.
* **Tasks:**
    * Record 12-13 samples of "Standing" (5-10 seconds each, phone at waist).
    * Record 12-13 samples of "Walking" (5-10 seconds each, consistent pace).
    * Record 12-13 samples of "Jumping" (5-10 seconds each, 3-5 continuous jumps).
    * Record 12-13 samples of "Still" (5-10 seconds each, phone on flat surface).
    * Rename each file immediately after recording for easy identification (e.g., `walking_01.csv`, `standing_01.csv`).

**Card 1.3**
* **Title:** `[Data Collection] 1.3: Record Unseen Test Dataset`
* **Description:** Collect a *new*, separate set of recordings that will *not* be used for training. This is crucial for the "Model Evaluation with Unseen Data" requirement.
* **Tasks:**
    * In a new session (or different environment), record 2-3 new samples of "Standing".
    * Record 2-3 new samples of "Walking".
    * Record 2-3 new samples of "Jumping".
    * Record 2-3 new samples of "Still".
    * Clearly name these files to mark them as test data (e.g., `test_walking_01.csv`).

**Card 1.4**
* **Title:** `[Data Collection] 1.4: Transfer and Organize Raw Data`
* **Description:** Move all collected sensor files from your smartphone to your project repository and organize them into a clean directory structure.
* **Tasks:**
    * Transfer all .csv files from your phone to your local machine.
    * Create a `/data/` directory in your project.
    * Inside `/data/`, create `/raw/train/` and `/raw/test/` subdirectories.
    * Move the training/validation files into `/data/raw/train/`.
    * Move the unseen test files into `/data/raw/test/`.
    * Add a `README.md` in the `/data/` folder explaining the structure.
    * Add `*.csv` to your `.gitignore` file to avoid committing large data files to Git.

---

### **Epic 2: Feature Extraction**

This phase involves writing Python code to process the raw sensor data into meaningful "observations" for the HMM.

**Card 2.1**
* **Title:** `[Feature Extraction] 2.1: Build Data Loading & Preprocessing Script`
* **Description:** Write a Python function to load a raw CSV file from Sensor Logger, clean it, and make it ready for feature extraction.
* **Tasks:**
    * Create the main Jupyter Notebook (`HMM_Project.ipynb`).
    * Import `pandas`, `numpy`, and `os`/`glob`.
    * Write a function `load_data(filepath)` that reads a CSV into a Pandas DataFrame.
    * Ensure the timestamp column is correctly parsed.
    * Handle any potential missing values (e.g., `dropna()`).
    * Write a script to loop through all files in `/data/raw/train/` and load them into a list of DataFrames, storing their corresponding activity label (e.g., from the filename).

**Card 2.2**
* **Title:** `[Feature Extraction] 2.2: Implement Sliding Window & Time-Domain Features`
* **Description:** Create a function to segment the data using a sliding window and calculate time-domain features for each window.
* **Tasks:**
    * Define a window size (e.g., 50 samples = 1 second) and an overlap (e.g., 25 samples = 50% overlap).
    * Write a function to calculate `mean` for all 6 axes (accel_x/y/z, gyro_x/y/z).
    * Write a function to calculate `std deviation` and `variance` for all 6 axes.
    * Write a function to calculate Signal Magnitude Area (SMA) for both accelerometer and gyroscope.
    * Write a function to calculate `correlation` between sensor axes (e.g., `corr(accel_x, accel_y)`).
    * Create a main processing loop that applies this sliding window to all loaded DataFrames.

**Card 2.3**
* **Title:** `[Feature Extraction] 2.3: Implement Frequency-Domain Features`
* **Description:** Enhance the feature set by calculating frequency-domain features (FFT) for each window.
* **Tasks:**
    * Import `scipy.fft`.
    * Write a function to apply FFT to a window of data for each sensor axis.
    * From the FFT result, extract the `dominant frequency` (frequency with max magnitude).
    * Extract the `spectral energy` (sum of squared FFT magnitudes).
    * Integrate these new features into the main processing loop from Card 2.2.

**Card 2.4**
* **Title:** `[Feature Extraction] 2.4: Assemble Final Observation Sequences (X) and Labels (Z)`
* **Description:** Combine all features and labels into the final processed datasets that will be fed into the HMM.
* **Tasks:**
    * Create `X_train`: a list or array where each element is a sequence of feature vectors (observations) from one recording.
    * Create `Z_train`: a corresponding list/array of the *true* activity labels (the hidden states) for each time window.
    * Save the processed data (e.g., as `.npy` or `.pkl` files) in a new `/data/processed/` directory.
    * Repeat this entire feature extraction process for the test data in `/data/raw/test/` and save the outputs as `X_test` and `Z_test`.

---

### **Epic 3: HMM Implementation & Training**

This is the core machine learning phase where you build, train, and decode the model.

**Card 3.1**
* **Title:** `[Model] 3.1: Setup HMM Environment & Model Definition`
* **Description:** Install the `hmmlearn` library and define the HMM structure conceptually before coding.
* **Tasks:**
    * Run `pip install hmmlearn` in your environment.
    * In your notebook, import `hmm.GaussianHMM` from `hmmlearn`.
    * In a markdown cell, formally define your HMM components:
        * **Hidden States ($Z$):** 4 states (Standing, Walking, Jumping, Still).
        * **Observations ($X$):** The feature vectors (e.g., `[mean_ax, std_gy, ..._energy]`).
        * **Transition ($A$):** $P(state_t | state_{t-1})$
        * **Emission ($B$):** $P(observation_t | state_t)$ - This will be a Gaussian mixture.
        * **Initial ($\pi$):** $P(state_1)$

**Card 3.2**
* **Title:** `[Model] 3.2: (Optional) Train HMM using Baum-Welch Algorithm`
* **Description:** Instantiate and train a Gaussian HMM using the `hmmlearn` library. The `.fit()` method implements the Baum-Welch algorithm to optimize model parameters.
* **Tasks:**
    * Load the processed `X_train` data.
    * Instantiate `hmm.GaussianHMM` with `n_components=4` (for 4 activities).
    * Set `covariance_type="diag"` (or "full", "tied").
    * Set `n_iter` (e.g., 100) and `tol` (e.g., 1e-2) to control training.
    * Call the `.fit(X_train)` method to train the model.
    * After fitting, extract the learned parameters: `model.transmat_` ($A$), `model.means_` & `model.covars_` ($B$), and `model.startprob_` ($\pi$).

**Card 3.3**
* **Title:** `[Model] 3.3: Implement Viterbi Algorithm for Decoding`
* **Description:** Use the trained model to decode the most likely sequence of hidden activities from the *unseen* test observation data.
* **Tasks:**
    * Load the processed `X_test` data.
    * Call the `model.predict(X_test)` method. This runs the Viterbi algorithm.
    * Store the output as `Z_pred` (the predicted sequence of hidden states).

**Card 3.4**
* **Title:** `[Model] 3.4: Create Required Visualizations`
* **Description:** Generate the two plots required by the assignment: the transition matrix heatmap and the decoded sequence plot.
* **Tasks:**
    * Import `matplotlib.pyplot` and `seaborn`.
    * Use `seaborn.heatmap` to plot the `model.transmat_` ($A$).
    * Add labels (Standing, Walking, etc.) to the x and y axes.
    * Annotate the heatmap with the probability values.
    * Use `matplotlib.pyplot.plot` to create a time-series plot comparing the "ground truth" labels (`Z_test`) against the "predicted labels" (`Z_pred`).
    * Add a legend, title, and axis labels.

---

### **Epic 4: Model Evaluation**

This phase focuses on quantifying your model's performance using the unseen test data.

**Card 4.1**
* **Title:** `[Evaluation] 4.1: Calculate Core Performance Metrics`
* **Description:** Compare the Viterbi-decoded states (`Z_pred`) against the ground truth states (`Z_test`) to calculate overall accuracy and a confusion matrix.
* **Tasks:**
    * Import `sklearn.metrics`.
    * Calculate the `accuracy_score(Z_test, Z_pred)`.
    * Generate and plot the `confusion_matrix(Z_test, Z_pred)` with state labels.

**Card 4.2**
* **Title:** `[Evaluation] 4.2: Calculate Per-Class Metrics (Sensitivity & Specificity)`
* **Description:** Using the confusion matrix, calculate the per-class sensitivity and specificity for the final report table.
* **Tasks:**
    * Write a function that iterates through the confusion matrix to calculate:
        * True Positives (TP), False Positives (FP), True Negatives (TN), False Negatives (FN) for *each* of the 4 classes.
    * Calculate `Sensitivity` (Recall) for each class: $TP / (TP + FN)$.
    * Calculate `Specificity` for each class: $TN / (TN + FP)$.

**Card 4.3**
* **Title:** `[Evaluation] 4.3: Populate Final Evaluation Table`
* **Description:** Format all calculated metrics into the specific table required by the assignment.
* **Tasks:**
    * Create a Pandas DataFrame (or markdown table) with columns: `State (Activity)`, `Number of Samples`, `Sensitivity`, `Specificity`.
    * Fill in the table with the values calculated in Card 4.2.
    * Add a final row or caption for the `Overall Accuracy` (from Card 4.1).

---

### **Epic 5: Analysis & Reflection**

This phase is about thinking critically about your results and drafting the discussion section of your report.

**Card 5.1**
* **Title:** `[Analysis] 5.1: Write Analysis of Model Performance (Confusion Matrix)`
* **Description:** Draft the analysis section discussing which activities were easiest or hardest to distinguish, based on the confusion matrix.
* **Tasks:**
    * Identify the most common misclassifications (e.g., "Standing" predicted as "Still").
    * Hypothesize *why* these errors occurred (e.g., "feature vectors are too similar").
    * Identify which activities were classified most accurately.
    * Write a paragraph summarizing these findings.

**Card 5.2**
* **Title:** `[Analysis] 5.2: Write Analysis of Transition Probabilities (Heatmap)`
* **Description:** Draft the analysis section on how the learned transition matrix ($A$) reflects realistic human behavior patterns.
* **Tasks:**
    * Analyze the transition matrix heatmap from Card 3.4.
    * Check for high self-transition probabilities (e.g., `P(walking|walking)` should be high).
    * Check for logical transitions (e.g., `P(jumping|standing)`) vs. illogical ones.
    * Discuss any surprising or unrealistic probabilities the model learned.

**Card 5.3**
* **Title:** `[Analysis] 5.3: Write Reflection on Data Quality & Improvements`
* **Description:** Draft the reflection on data collection challenges and brainstorm potential improvements for the model.
* **Tasks:**
    * Discuss how sensor noise or the 50-100 Hz sampling rate might have affected the model.
    * List 3-5 potential improvements (e.g., "add more data," "engineer new features like 'jerk'," "use a different covariance type," "try different window sizes").

---

### **Epic 6: Final Deliverables**

This final phase is about assembling all your work into the three required submission items.

**Card 6.1**
* **Title:** `[Submission] 6.1: Clean and Comment Python Notebook`
* **Description:** Finalize the Jupyter Notebook, ensuring it is clean, well-commented, and runs from top to bottom without errors.
* **Tasks:**
    * Add markdown cells to explain each major step (Data Loading, Feature Eng., Training, etc.).
    * Add inline code comments to explain complex functions.
    * Clear all outputs, then "Restart Kernel and Run All Cells" to ensure reproducibility.
    * Save the final `HMM_Project.ipynb` file.

**Card 6.2**
* **Title:** `[Submission] 6.2: Package Dataset Files`
* **Description:** Create a single, organized folder or .zip file of your raw dataset.
* **Tasks:**
    * Create a final `dataset` folder.
    * Copy the `/data/raw/` contents (both `train` and `test` folders) into it.
    * Ensure the `README.md` from Card 1.4 is included.
    * (Optional) Create a .zip file of this folder if required for submission.

**Card 6.3**
* **Title:** `[Submission] 6.3: Write Final 4-6 Page Report`
* **Description:** Assemble all written analysis, visualizations, and tables into the final PDF report.
* **Tasks:**
    * Create a document (e.g., Google Doc, Word, or LaTeX).
    * Write the "Background and motivation" section.
    * Write the "Data collection and preprocessing" section (detailing app, features, windowing).
    * Write the "HMM setup and implementation" section (defining the model).
    * Create the "Results and interpretation" section:
        * Embed the transition matrix heatmap (from Card 3.4).
        * Embed the decoded sequence plot (from Card 3.4).
        * Embed the final metrics table (from Card 4.3).
    * Create the "Discussion and conclusion" section:
        * Insert the written analysis from Cards 5.1, 5.2, and 5.3.
    * Proofread the entire report for clarity, grammar, and length.
    * Export the final document as `report.pdf`.

**Card 6.4**
* **Title:** `[Submission] 6.4: Final Submission Check`
* **Description:** Double-check all deliverables against the assignment rubric before submitting.
* **Tasks:**
    * Confirm you have `report.pdf` (4-6 pages).
    * Confirm you have `HMM_Project.ipynb`.
    * Confirm you have the `dataset` files (.csv).
    * Check that all parts of the rubric are addressed.
    * Submit the assignment.