import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def register_ann_tools(mcp):

    @mcp.tool()
    def ann_diabetes_prediction(
        preg: int,
        plas: float,
        pres: float,
        skin: float,
        insu: float,
        mass: float,
        pedi: float,
        age: int
    ) -> dict:
        """
        Run the existing ANN research model
        on an eight-feature tabular input.

        Educational research output only.
        Not a medical diagnosis.
        """

        if any(value < 0 for value in [
            preg, plas, pres, skin,
            insu, mass, pedi, age
        ]):
            return {
                "status": "ERROR",
                "message": "Negative values are not accepted."
            }

        # Reuse your existing ANN service.
        from backend.services import ann_service

        predict_fn = getattr(ann_service, "predict_diabetes", None) or getattr(ann_service, "predict", None)
        if predict_fn is None:
            return {
                "status": "ERROR",
                "message": "ANN prediction function not found in ann_service."
            }

        result = predict_fn({
            "preg": preg,
            "plas": plas,
            "pres": pres,
            "skin": skin,
            "insu": insu,
            "mass": mass,
            "pedi": pedi,
            "age": age
        })

        return {
            "status": "SUCCESS",
            "research_result": result,
            "disclaimer": (
                "Educational research output only. "
                "Not for diagnosis or treatment."
            )
        }
