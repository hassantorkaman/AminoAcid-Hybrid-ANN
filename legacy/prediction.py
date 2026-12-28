"""Historical interactive inference fragment.

This example depends on model_save_path, scaler, pca and pd from the original
training environment. Those dependencies are not defined or loaded here; the
file is not a self-contained prediction program. Logic is intentionally
preserved for provenance, not offered as a supported application entry point.
"""


from tensorflow.keras.models import load_model

loaded_model = load_model(model_save_path)


# Historical interactive prediction example.

def predict_label(AT, DPX, ASA, Average_Bfactor, CX, RMSF, kdHydrophobicity):
    # Construct a dataframe with the seven numerical input features.
    user_input = pd.DataFrame({
        'AT': [AT],
        'DPX': [DPX],
        'ASA': [ASA],
        'Average Bfactor': [Average_Bfactor],
        'CX': [CX],
        'RMSF': [RMSF],
        'kdHydrophobicity': [kdHydrophobicity]
    })

    user_input_array = user_input.values
    user_input_normalized = scaler.transform(user_input_array)
    user_input_pca = pca.transform(user_input_normalized)

    # Generate a prediction with the historical fitted classifier.
    prediction1 = loaded_model.predict(user_input_pca)
    prediction_dnn = [1 if p > 0.5 else 0 for p in prediction1]

    # Display the predicted class.
    if prediction_dnn[0] == 1:
        print("The model predicts a positive label (1).")
    else:
        print("The model predicts a negative label (0).")



# Collect numerical feature values interactively.
AT = float(input("Enter AT value: "))
DPX = float(input("Enter DPX value: "))
ASA = float(input("Enter ASA value: "))
Average_Bfactor = float(input("Enter Average Bfactor value: "))
CX = float(input("Enter CX value: "))
RMSF = float(input("Enter RMSF value: "))
kdHydrophobicity = float(input("Enter kdHydrophobicity value: "))

# Invoke the interactive prediction function.
predict_label(AT, DPX, ASA, Average_Bfactor, CX, RMSF, kdHydrophobicity)
