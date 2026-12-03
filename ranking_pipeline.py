
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import gensim.downloader as gensim_api
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics.pairwise import cosine_similarity


# --- Project Configuration ---

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "config.json", encoding="utf-8") as file:
    CONFIG = json.load(file)


# --- Text Preprocessing ---

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"\bhr\b", "human resources", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --- Word2Vec Vocabulary Matching ---

def find_word2vec_token(token, model):
    for variant in [token, token.capitalize(), token.upper()]:
        if variant in model.key_to_index:
            return variant

    return None


# --- Candidate Ranking Pipeline ---

class CandidateRankingPipeline:

    def __init__(self, embedding_model, config):
        self.embedding_model = embedding_model
        self.config = config
        self.epochs = config["ranknet"]["epochs_per_feedback"]
        self.seed = config["random_seed"]
        self.starred_ids = []
        self.feedback_records = []
        self.ranking_snapshots = []
        self.updated_ranking = None

    # --- Generate Semantic Embeddings ---

    def embed_text(self, text):
        tokens = preprocess_text(text).split()
        vectors = []

        for token in tokens:
            matched = find_word2vec_token(
                token, self.embedding_model
            )

            if matched is not None:
                vectors.append(self.embedding_model[matched])

        if not vectors:
            return np.zeros(
                self.embedding_model.vector_size,
                dtype=np.float32
            )

        vector = np.mean(vectors, axis=0).astype(np.float32)
        norm = np.linalg.norm(vector)

        return vector / norm if norm > 0 else vector

    # --- Initialize Candidate Ranking ---

    def initialize(self, dataset, query):
        required_columns = {
            "id", "job_title", "location", "connection"
        }

        missing = required_columns - set(dataset.columns)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        if dataset.empty:
            raise ValueError("Dataset cannot be empty.")

        if dataset["id"].isna().any():
            raise ValueError("Candidate IDs cannot be null.")

        if not dataset["id"].is_unique:
            raise ValueError("Candidate IDs must be unique.")

        if not preprocess_text(query):
            raise ValueError("Recruitment query cannot be empty.")

        self.data = dataset.copy().reset_index(drop=True)
        self.query = query

        self.starred_ids = []
        self.feedback_records = []
        self.ranking_snapshots = []
        self.updated_ranking = None

        self.candidate_embeddings = np.vstack([
            self.embed_text(title)
            for title in self.data["job_title"].fillna("")
        ])

        query_embedding = self.embed_text(query).reshape(1, -1)

        if np.isclose(np.linalg.norm(query_embedding), 0):
            raise ValueError(
                "Query contains no recognized Word2Vec vocabulary."
            )

        self.initial_scores = cosine_similarity(
            self.candidate_embeddings,
            query_embedding
        ).flatten()

        self.features = np.column_stack([
            self.candidate_embeddings,
            self.initial_scores
        ]).astype(np.float32)

        self.id_to_index = {
            str(candidate_id): index
            for index, candidate_id in enumerate(self.data["id"])
        }

        self.initial_ranking = self.data[
            ["id", "job_title", "location", "connection"]
        ].copy()

        self.initial_ranking["initial_similarity"] = (
            self.initial_scores
        )

        self.initial_ranking = (
            self.initial_ranking
            .sort_values(
                ["initial_similarity", "id"],
                ascending=[False, True],
                kind="mergesort"
            )
            .reset_index(drop=True)
        )

        self.initial_ranking.insert(
            0,
            "initial_rank",
            np.arange(1, len(self.initial_ranking) + 1)
        )

        self.build_ranknet()

        return self.initial_ranking.copy()

    # --- RankNet Architecture ---

    def build_ranknet(self):
        tf.keras.utils.set_random_seed(self.seed)

        settings = self.config["ranknet"]

        self.ranknet = keras.Sequential([
            layers.Input(shape=(self.features.shape[1],)),
            layers.Dense(
                settings["hidden_layers"][0],
                activation=settings["activation"]
            ),
            layers.Dropout(settings["dropout"]),
            layers.Dense(
                settings["hidden_layers"][1],
                activation=settings["activation"]
            ),
            layers.Dense(1)
        ], name="Candidate_RankNet")

        self.optimizer = keras.optimizers.Adam(
            learning_rate=settings["learning_rate"]
        )

    # --- Pairwise RankNet Training ---

    def train_ranknet(self):
        positive_indices = [
            self.id_to_index[str(candidate_id)]
            for candidate_id in self.starred_ids
        ]

        negative_indices = [
            index
            for index, candidate_id in enumerate(self.data["id"])
            if candidate_id not in self.starred_ids
        ]

        if not negative_indices:
            raise ValueError("No unstarred candidates remain.")

        positive_features = np.asarray([
            self.features[pos]
            for pos in positive_indices
            for neg in negative_indices
        ], dtype=np.float32)

        negative_features = np.asarray([
            self.features[neg]
            for pos in positive_indices
            for neg in negative_indices
        ], dtype=np.float32)

        positive_tensor = tf.convert_to_tensor(positive_features)
        negative_tensor = tf.convert_to_tensor(negative_features)

        for _ in range(self.epochs):

            with tf.GradientTape() as tape:
                positive_scores = self.ranknet(
                    positive_tensor, training=True
                )

                negative_scores = self.ranknet(
                    negative_tensor, training=True
                )

                loss = tf.reduce_mean(
                    tf.nn.softplus(
                        negative_scores - positive_scores
                    )
                )

            gradients = tape.gradient(
                loss,
                self.ranknet.trainable_variables
            )

            self.optimizer.apply_gradients(
                zip(gradients, self.ranknet.trainable_variables)
            )

        return float(loss.numpy())

    # --- Recruiter Feedback and Re-Ranking ---

    def star_candidate(self, candidate_id):
        candidate_key = str(candidate_id).strip()

        if candidate_key not in self.id_to_index:
            raise ValueError("Candidate ID not found.")

        actual_id = self.data.iloc[
            self.id_to_index[candidate_key]
        ]["id"]

        if actual_id in self.starred_ids:
            print(f"Candidate {actual_id} is already starred.")
            return self.updated_ranking.copy()

        if len(self.starred_ids) >= len(self.data) - 1:
            raise ValueError(
                "At least one unstarred candidate is required."
            )

        self.starred_ids.append(actual_id)

        training_loss = self.train_ranknet()

        raw_scores = self.ranknet(
            self.features,
            training=False
        ).numpy().flatten()

        fit_scores = tf.sigmoid(raw_scores).numpy()

        ranking = self.data[
            ["id", "job_title", "location", "connection"]
        ].copy()

        ranking["ranknet_score"] = raw_scores
        ranking["fit"] = fit_scores

        ranking = (
            ranking
            .sort_values(
                ["fit", "id"],
                ascending=[False, True],
                kind="mergesort"
            )
            .reset_index(drop=True)
        )

        ranking.insert(
            0,
            "updated_rank",
            np.arange(1, len(ranking) + 1)
        )

        self.updated_ranking = ranking.copy()

        feedback_step = len(self.starred_ids)

        self.feedback_records.append({
            "feedback_step": feedback_step,
            "starred_candidate_id": actual_id,
            "pairwise_loss": training_loss
        })

        snapshot = ranking.copy()
        snapshot["feedback_step"] = feedback_step
        snapshot["starred_candidate_id"] = actual_id

        self.ranking_snapshots.append(snapshot)

        return ranking.copy()

    # --- Collect Ranking Outputs ---

    def get_outputs(self):
        feedback_history = pd.DataFrame(
            self.feedback_records,
            columns=[
                "feedback_step",
                "starred_candidate_id",
                "pairwise_loss"
            ]
        )

        ranking_history = (
            pd.concat(
                self.ranking_snapshots,
                ignore_index=True
            )
            if self.ranking_snapshots
            else pd.DataFrame()
        )

        combined = self.initial_ranking.copy()

        if self.updated_ranking is not None:
            combined = combined.merge(
                self.updated_ranking[
                    ["id", "updated_rank", "ranknet_score", "fit"]
                ],
                on="id",
                validate="one_to_one"
            )

            combined["rank_change"] = (
                combined["initial_rank"]
                - combined["updated_rank"]
            )

            combined = combined.sort_values(
                "updated_rank"
            ).reset_index(drop=True)

        combined["starred"] = combined["id"].isin(
            self.starred_ids
        )

        return {
            "initial_ranking": self.initial_ranking.copy(),
            "feedback_history": feedback_history,
            "updated_ranking": (
                self.updated_ranking.copy()
                if self.updated_ranking is not None
                else pd.DataFrame()
            ),
            "ranking_history": ranking_history,
            "combined_results": combined
        }
    

    # --- Export Recruiter Feedback ---

    def export_feedback(self, output_file):

        feedback_data = {
            "recruitment_query": self.query,
            "total_candidates": len(self.data),
            "total_feedback_actions": len(self.starred_ids),
            "starred_candidate_ids": self.starred_ids,
            "feedback_history": self.feedback_records
        }

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(
                feedback_data,
                file,
                indent=4,
                default=lambda value: value.item()
                if isinstance(value, np.generic)
                else str(value)
            )

        print(f"Feedback history exported to: {output_file}")


    # --- Export Ranking Results ---

    def export_results(self, output_file):
        outputs = self.get_outputs()

        sheet_mapping = {
            "Initial Ranking": "initial_ranking",
            "Feedback History": "feedback_history",
            "Updated Ranking": "updated_ranking",
            "Ranking History": "ranking_history",
            "Combined Results": "combined_results"
        }

        with pd.ExcelWriter(
            output_file,
            engine="openpyxl"
        ) as writer:

            for sheet_name, output_key in sheet_mapping.items():

                outputs[output_key].to_excel(
                    writer,
                    sheet_name=sheet_name,
                    index=False
                )

                worksheet = writer.sheets[sheet_name]
                worksheet.freeze_panes = "A2"
                worksheet.auto_filter.ref = worksheet.dimensions

                for column_cells in worksheet.columns:
                    column_letter = column_cells[0].column_letter

                    max_length = max(
                        len(str(cell.value))
                        if cell.value is not None else 0
                        for cell in column_cells
                    )

                    worksheet.column_dimensions[column_letter].width = (
                        min(max(max_length + 3, 14), 55)
                    )

        print(f"\nResults exported to: {output_file}")


# --- Interactive Execution ---

def main():
    data_path = BASE_DIR / CONFIG["data"]["input_file"]

    if not data_path.exists():
        print("Candidate dataset not found.")
        print(f"Expected file: {data_path}")
        return

    dataset = pd.read_excel(data_path)

    print("\nLoading Word2Vec model...")

    embedding_model = gensim_api.load(
        CONFIG["embedding"]["model"]
    )

    pipeline = CandidateRankingPipeline(
        embedding_model=embedding_model,
        config=CONFIG
    )

    top_n = CONFIG["ranking"]["top_n"]

    query = input(
        "\nEnter recruitment search query: "
    ).strip()

    initial_ranking = pipeline.initialize(dataset, query)

    print("\nInitial Candidate Ranking")

    print(
        initial_ranking[
            ["initial_rank", "id", "job_title", "initial_similarity"]
        ].head(top_n).round(4).to_string(index=False)
    )

    while True:

        candidate_id = input(
            "\nEnter Candidate ID to star (or 'done'): "
        ).strip()

        if candidate_id.lower() == "done":
            break

        try:
            updated_ranking = pipeline.star_candidate(
                candidate_id
            )

            print(f"\nUpdated Ranking After Starring {candidate_id}")

            print(
                updated_ranking[
                    ["updated_rank", "id", "job_title", "fit"]
                ].head(top_n).round(4).to_string(index=False)
            )

            print("\nStarred Candidates:", pipeline.starred_ids)

        except ValueError as error:
            print("Error:", error)

    if not pipeline.starred_ids:
        print("\nNo recruiter feedback was provided.")
        return

    output_file = BASE_DIR / CONFIG["output"]["ranking_results"]

    pipeline.export_results(output_file)

    print("\nFeedback session completed.")


    # --- Save Recruiter Feedback History ---

    feedback_file = BASE_DIR / CONFIG["output"]["feedback_history"]

    pipeline.export_feedback(feedback_file)



if __name__ == "__main__":
    main()
