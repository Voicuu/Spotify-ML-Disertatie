from __future__ import annotations

import pickle
from pathlib import Path
from itertools import chain

import pandas as pd
import streamlit as st

from spotify_ml.config import MODEL_DIR
from spotify_ml.data_loading import load_and_clean_data
from spotify_ml.modeling import model_artifact_name, run_models
from spotify_ml.transformation import transform_data


MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train_and_save_models(df: pd.DataFrame, model_dir: Path) -> None:
    (
        X_train_preprocessed,
        X_test_preprocessed,
        y_train,
        y_test,
        _,
        column_transformer,
    ) = transform_data(df, [])

    run_models(X_train_preprocessed, X_test_preprocessed, y_train, y_test, model_dir)

    with open(model_dir / "column_transformer.pkl", "wb") as f:
        pickle.dump(column_transformer, f)


def load_model_and_transformer(model_dir: Path):
    best_model_name_path = model_dir / "best_model_name.txt"

    if not best_model_name_path.is_file():
        df = load_and_clean_data()
        train_and_save_models(df, model_dir)

    if best_model_name_path.is_file():
        best_model_name = best_model_name_path.read_text().strip()
        best_model_path = model_dir / model_artifact_name(best_model_name)
        column_transformer_path = model_dir / "column_transformer.pkl"

        if best_model_path.is_file() and column_transformer_path.is_file():
            with open(best_model_path, "rb") as f:
                best_model = pickle.load(f)
            with open(column_transformer_path, "rb") as f:
                column_transformer = pickle.load(f)
            return best_model, column_transformer
    return None, None


def predict_and_save_results(artists_list, model, column_transformer, model_dir: Path):
    df = load_and_clean_data()

    _, _, _, _, cases_with_mode, _ = transform_data(df, artists_list)

    if cases_with_mode.empty:
        return pd.DataFrame()

    prediction_features = cases_with_mode.drop(
        ["explicit", "id", "release_date"],
        axis=1,
        errors="ignore",
    )

    prediction_features_transformed = column_transformer.transform(prediction_features)

    cases_with_mode["predicted_popularity"] = model.predict(
        prediction_features_transformed
    )

    cases_with_mode_path = model_dir / "cases_with_mode.csv"
    cases_with_mode.to_csv(cases_with_mode_path, index=False)

    return cases_with_mode[
        ["artists", "name", "popularity", "popularity_level", "predicted_popularity"]
    ]


def display_prediction_table(predictions_df: pd.DataFrame) -> None:
    def highlight(row):
        correct = "background-color: #8BC34A;"
        incorrect = "background-color: #E57373;"
        default = ""

        if row["popularity_level"] == row["predicted_popularity"]:
            return [default, default, default, correct, correct]
        return [default, default, default, incorrect, incorrect]

    st.dataframe(predictions_df.style.apply(highlight, axis=1).hide(axis="index"))


def main() -> None:
    st.set_page_config(
        layout="wide", page_title="Licenta Voicu Andrei-Ciprian", page_icon="🎵"
    )

    st.title("Predicția Popularității pe Spotify")

    st.sidebar.image("images/logo.png", width=280)
    st.sidebar.header("📚 Despre")
    st.sidebar.info(
        """
Acest tool folosește învățarea automată pentru a prezice popularitatea melodiilor de pe Spotify.
Pentru mai multe informații și codul sursă, vizitați repo-ul meu de [GitHub](https://github.com/Voicuu/Spotify-ML-Licenta).
"""
    )

    st.markdown(
        """
### Salut 👋

Pornește într-o călătorie muzicală pentru a descoperi potențialul ascuns al melodiilor de pe Spotify.
Algoritmii noștri avansati de învățare automată analizează esența caracteristicilor muzicale pentru a dezvălui probabilitatea ca o melodie să ajungă în topuri.

### Cum funcționează? 🤔
1. **Selectează Artiștii**: Alege dintr-o varietate de muzicieni talentați din bara laterală.
2. **Prezicerea Hitului**: Cu doar un clic, începe procesul de prezicere a popularității.
3. **Rezultate**: Explorează elementele care dau unei melodii popularitatea sa pe Spotify.
""",
        unsafe_allow_html=True,
    )

    df = load_and_clean_data()

    with st.form(key="user_input_form"):
        all_artists = sorted(set(chain.from_iterable(df["artists"])))
        user_artists = st.multiselect(
            "🎤 Selectează artiștii",
            options=all_artists,
            help=(
                "Selectează unul sau mai mulți artiști pentru a prezice popularitatea "
                "melodiilor lor pe Spotify."
            ),
            placeholder="Alege artiștii",
        )
        submit_button = st.form_submit_button("🔍 Prezice popularitatea")

    if submit_button:
        with st.spinner("Prezicere în curs..."):
            best_model, column_transformer = load_model_and_transformer(MODEL_DIR)

            if user_artists and best_model and column_transformer:
                all_individual_artist_predictions = []

                for artist in user_artists:
                    artist_data = df[df["artists"].apply(lambda x: artist in x)]
                    if artist_data.empty:
                        st.error(
                            f"Artistul '{artist}' nu a fost găsit în setul de date. Te rog să alegi un alt artist."
                        )
                        continue

                    individual_artist_predictions = predict_and_save_results(
                        [artist], best_model, column_transformer, MODEL_DIR
                    )
                    if (
                        individual_artist_predictions is not None
                        and not individual_artist_predictions.empty
                    ):
                        all_individual_artist_predictions.append(
                            individual_artist_predictions
                        )

                if all_individual_artist_predictions:
                    st.success("Prezicerea a fost realizată cu succes! 🎉")

                    st.subheader("Rezultatele prezicerii:")
                    st.text(
                        "Mai jos sunt afișate predicțiile pentru popularitatea melodiilor artiștilor aleși: "
                    )

                    predictions_df = pd.concat(all_individual_artist_predictions)
                    display_prediction_table(predictions_df)
                else:
                    st.error(
                        "Nu s-a putut realiza prezicerea popularității pentru niciun artist. Te rog să alegi alt artist și să încerci din nou."
                    )
            else:
                st.error("Vă rugăm să alegeți cel puțin un artist și să încercați din nou.")


if __name__ == "__main__":
    main()
