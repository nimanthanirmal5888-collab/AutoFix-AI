"""Multi-agent workflow coordinator for AutoFix AI.

This module reuses the project's existing ML model, Gemini functions,
repair-category dataset, and cost estimator. It does not create a second
model or change the existing data formats.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from interactive_diagnosis import (
    generate_followup_questions,
    analyze_followup_answers,
)
from cost_estimator import estimate_repair_cost


logger = logging.getLogger("autofix.multi_agent")


def _clean_symptom(text: str) -> str:
    """Keep preprocessing consistent with the existing Flask application."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _confidence_message(confidence: float) -> str:
    if confidence < 50:
        return (
            "Low confidence: The prediction is uncertain. "
            "Please consult a qualified mechanic."
        )
    if confidence < 75:
        return "Moderate confidence: Further inspection is recommended."
    return (
        "High confidence: The model found a stronger match, "
        "but professional verification is still required."
    )


class VehicleDiagnosisAgent:
    """Uses the existing TF-IDF and calibrated Linear SVM as its diagnostic tool."""

    name = "Vehicle Diagnosis Agent"

    def __init__(self, model: Any, vectorizer: Any) -> None:
        self.model = model
        self.vectorizer = vectorizer

    def run(
        self, symptom: str, transmission_type: str = "Not specified"
    ) -> dict[str, Any]:
        allowed_transmissions = {
            "manual": "Manual",
            "automatic": "Automatic",
            "not specified": "Not specified",
        }
        transmission = allowed_transmissions.get(
            str(transmission_type).strip().lower(), "Not specified"
        )
        model_input = _clean_symptom(
            f"Transmission {transmission}. Symptom {symptom}"
        )
        symptom_vector = self.vectorizer.transform([model_input])
        prediction = str(self.model.predict(symptom_vector)[0])

        probabilities = self.model.predict_proba(symptom_vector)[0]
        confidence = round(float(max(probabilities)) * 100, 2)

        result = {
            "prediction": prediction,
            "confidence": confidence,
            "confidence_message": _confidence_message(confidence),
        }
        logger.info("%s completed: predicted category %s", self.name, prediction)
        return result


class FollowUpQuestionAgent:
    """Uses Gemini to ask clarifying questions after the ML prediction."""

    name = "Follow-up Question Agent"

    def run(
        self,
        symptom: str,
        prediction: str,
        make: str,
        vehicle_model: str,
        year: str,
        transmission_type: str = "Not specified",
    ) -> list[str]:
        try:
            questions = generate_followup_questions(
                symptom=symptom,
                prediction=prediction,
                make=make,
                model=vehicle_model,
                year=year,
                transmission_type=transmission_type,
            )

            if (
                not isinstance(questions, list)
                or len(questions) != 3
                or not all(isinstance(item, str) and item.strip() for item in questions)
            ):
                raise ValueError(
                    "The Follow-up Question Agent did not return three valid questions."
                )

            logger.info("%s completed: generated 3 Gemini questions", self.name)
            return [item.strip() for item in questions]

        except Exception:
            logger.exception(
                "%s failed; using built-in fallback questions", self.name
            )
            return [
                "When does this problem usually happen (when starting, idling, accelerating, braking, or driving)?",
                "Have you noticed any warning lights, unusual sounds, smells, smoke, leaks, or vibrations?",
                "Did the problem begin suddenly, or has it gradually become worse?",
            ]


class RepairAnalysisAgent:
    """Uses Gemini to analyse the original symptoms and follow-up answers."""

    name = "Repair Analysis Agent"

    def run(
        self,
        symptom: str,
        prediction: str,
        make: str,
        vehicle_model: str,
        year: str,
        questions: list[str],
        answers: list[str],
        transmission_type: str = "Not specified",
    ) -> str:
        analysis = analyze_followup_answers(
            symptom=symptom,
            prediction=prediction,
            make=make,
            model=vehicle_model,
            year=year,
            questions=questions,
            answers=answers,
            transmission_type=transmission_type,
        )

        if not isinstance(analysis, str) or not analysis.strip():
            raise ValueError("The Repair Analysis Agent returned an empty response.")

        logger.info("%s completed", self.name)
        return analysis.strip()


class RepairRecommendationAgent:
    """Combines the existing category guidance and exact-match cost lookup."""

    name = "Repair Recommendation Agent"

    def __init__(self, problem_dataset: Any) -> None:
        self.problem_dataset = problem_dataset

    def run(
        self,
        prediction: str,
        make: str,
        vehicle_model: str,
        transmission_type: str = "Not specified",
    ) -> dict[str, Any]:
        required_columns = {
            "problem_category",
            "possible_cause",
            "recommended_action",
            "severity",
        }
        missing_columns = required_columns.difference(self.problem_dataset.columns)
        if missing_columns:
            raise ValueError(
                "vehicle_problems.csv is missing columns: "
                + ", ".join(sorted(missing_columns))
            )

        categories = self.problem_dataset["problem_category"].astype(str).str.strip().str.casefold()
        category_data = self.problem_dataset[categories == str(prediction).strip().casefold()]
        if category_data.empty:
            raise ValueError(f"No guidance records found for category: {prediction}")

        def most_common_value(column: str) -> str:
            values = category_data[column].dropna().astype(str).str.strip()
            values = values[values != ""]
            if values.empty:
                return "Information unavailable"
            modes = values.mode()
            return str(modes.iloc[0]) if not modes.empty else "Information unavailable"

        cost_estimate = estimate_repair_cost(
            repair_type=prediction,
            make=make,
            model=vehicle_model,
            transmission_type=transmission_type,
        )

        logger.info("%s completed", self.name)
        return {
            "possible_cause": most_common_value("possible_cause"),
            "recommended_action": most_common_value("recommended_action"),
            "severity": most_common_value("severity"),
            "cost_estimate": cost_estimate,
        }


class AutoFixCoordinator:
    """Central orchestrator that coordinates AutoFix AI's specialist agents."""

    def __init__(self, model: Any, vectorizer: Any, problem_dataset: Any) -> None:
        self.diagnosis_agent = VehicleDiagnosisAgent(model, vectorizer)
        self.followup_agent = FollowUpQuestionAgent()
        self.analysis_agent = RepairAnalysisAgent()
        self.recommendation_agent = RepairRecommendationAgent(problem_dataset)

    def start_diagnosis(
        self,
        symptom: str,
        make: str,
        vehicle_model: str,
        year: str,
        transmission_type: str = "Not specified",
    ) -> dict[str, Any]:
        """Run the diagnosis agent, then delegate question generation."""
        logger.info("Coordinator: starting diagnosis workflow")

        diagnosis = self.diagnosis_agent.run(symptom, transmission_type)
        questions = self.followup_agent.run(
            symptom=symptom,
            prediction=diagnosis["prediction"],
            make=make,
            vehicle_model=vehicle_model,
            year=year,
            transmission_type=transmission_type,
        )

        logger.info("Coordinator: initial diagnosis workflow completed")
        return {
            **diagnosis,
            "questions": questions,
        }

    def complete_diagnosis(
        self,
        symptom: str,
        prediction: str,
        make: str,
        vehicle_model: str,
        year: str,
        questions: list[str],
        answers: list[str],
        transmission_type: str = "Not specified",
    ) -> dict[str, Any]:
        """Verify the ML prediction, then coordinate analysis and recommendations."""
        logger.info("Coordinator: starting final analysis workflow")

        # Re-run the model on the server; do not trust a category posted by the browser.
        diagnosis_result = self.diagnosis_agent.run(symptom, transmission_type)
        verified_prediction = diagnosis_result["prediction"]

        if str(prediction).strip() != verified_prediction:
            logger.warning(
                "Submitted prediction did not match the model; using verified prediction %s",
                verified_prediction,
            )

        try:
            ai_explanation = self.analysis_agent.run(
                symptom=symptom,
                prediction=verified_prediction,
                make=make,
                vehicle_model=vehicle_model,
                year=year,
                questions=questions,
                answers=answers,
                transmission_type=transmission_type,
            )
            analysis_available = True
        except Exception:
            logger.exception("Coordinator: Repair Analysis Agent failed")
            ai_explanation = (
                "### Detailed AI Analysis Temporarily Unavailable\\n\\n"
                "Your initial machine-learning prediction is still available. "
                "Please consult a qualified mechanic for verification."
            )
            analysis_available = False

        recommendations = self.recommendation_agent.run(
            prediction=verified_prediction,
            make=make,
            vehicle_model=vehicle_model,
            transmission_type=transmission_type,
        )

        logger.info("Coordinator: final analysis workflow completed")
        return {
            "prediction": verified_prediction,
            "ai_explanation": ai_explanation,
            "analysis_available": analysis_available,
            "confidence": diagnosis_result["confidence"],
            **recommendations,
        }
