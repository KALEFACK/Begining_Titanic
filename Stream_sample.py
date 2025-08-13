import streamlit as st
import pandas as pd
import joblib

try:
    modele = joblib.load('random_forest_model.pkl')
except FileNotFoundError:
    st.error("Erreur : Le fichier du modèle ou du scaler est introuvable. Veuillez le placer dans le même dossier.")
    st.stop() # Arrête l'exécution si le fichier n'est pas trouvé

# Titre de l'application
st.title("Interface de Prédiction de votre Modèle")
st.write("Entrez les données pour obtenir une prédiction.")

# Création des champs de saisie pour les données
st.header("Données de l'individu")
pregnancies = st.number_input("Nombre de grossesses", min_value=0, max_value=20, value=2)
glucose = st.number_input("Glucose", min_value=0, max_value=200, value=138)
blood_pressure = st.number_input("Pression sanguine", min_value=0, max_value=150, value=62)
skin_thickness = st.number_input("Épaisseur de la peau", min_value=0, max_value=100, value=35)
insulin = st.number_input("Insuline", min_value=0, max_value=900, value=0)
bmi = st.number_input("IMC (Indice de Masse Corporelle)", min_value=0.0, max_value=70.0, value=33.6)
diabetes_pedigree = st.number_input("Fonction Pedigree Diabète", min_value=0.0, max_value=2.5, value=0.127)
age = st.number_input("Âge", min_value=1, max_value=120, value=47)

# Bouton de prédiction
if st.button("Prédire le résultat"):
    # Crée un DataFrame avec les données de l'utilisateur
    donnees_utilisateur = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age]], 
                                       columns=["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"])
    
    # Prétraitement des données (si nécessaire)
    # Par exemple : si vous avez un scaler, vous l'appliqueriez ici.
    # donnees_utilisateur_scaled = scaler.transform(donnees_utilisateur)

    # Faire la prédiction
    prediction = modele.predict(donnees_utilisateur)

    # Afficher le résultat
    st.subheader("Résultat de la prédiction")
    st.write(f"La prédiction est : {prediction[0]}")
    # Vous pouvez personnaliser le message en fonction de votre modèle
    # if prediction[0] == 1:
    #     st.error("Résultat POSITIF")
    # else:
    #     st.success("Résultat NÉGATIF")
