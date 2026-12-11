# ML-beginner-projects
Machine Learning Beginner Portfolio (Python)

A collection of three end-to-end machine learning projects built in Python using pandas, matplotlib, and scikit-learn. Each project follows a complete workflow: data cleaning, exploratory visualization, model training, and error analysis.

1. NASA Kepler Exoplanet Classification

• Goal: Classify space telescope signals (CONFIRMED exoplanets vs. FALSE POSITIVE detections) using planetary and stellar measurements.
• Tech Stack: pandas, matplotlib, RandomForestClassifier
• Key Results & Findings:
	• Achieved 99% accuracy on the initial baseline and identified data leakage from NASA's pre-computed koi_score feature via feature importance analysis.
	• Visualized the inverse relationship between orbital period (koi_period) and equilibrium temperature (koi_teq), confirming that close-orbiting planets exhibit significantly higher surface temperatures.

2. Titanic Passenger Survival Prediction

• Goal: Predict passenger survival (0 = No, 1 = Yes) from demographic and ticket records.
• Tech Stack: pandas, RandomForestClassifier
• Key Results & Findings:
	• Handled real-world messy data by imputing missing age values with the median, dropping sparse columns (cabin), and encoding categorical text features (sex, embarked) using pd.get_dummies().
	• Achieved ~78% test accuracy across unseen passenger records.

3. California Housing Price Prediction (Regression)

• Goal: Predict continuous median neighborhood house values (MedHouseVal) using income, house age, room averages, and geographic coordinates.
• Tech Stack: pandas, matplotlib, RandomForestRegressor
• Key Results & Findings:
	• Achieved an R² score of ~0.81 and a Mean Absolute Error (MAE) of ~$32,750 (0.3275 in $100k units).
	• Plotted Actual vs. Predicted prices and identified the U.S. Census $500,000 (5.0) price cap visible along the upper boundary of the dataset.

How to Run Locally

1. Clone this repository and open the folder in VS Code.
2. Create and activate a virtual environment:bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
Use code with caution.
3. Install required libraries:bash
pip install pandas scikit-learn matplotlib
Use code with caution.
4. Run any script (exoplanet.py, titanic_practice.py, or housing_practice.py).

