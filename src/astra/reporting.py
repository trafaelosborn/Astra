"""Prediction output without unsupported confidence probabilities."""

from pathlib import Path


def write_predictions(predictions, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        predictions.to_csv(path, index=False)
    elif suffix == ".docx":
        from docx import Document

        doc = Document()
        doc.add_heading(f"Astra forecast for {predictions['forecast_date'].iloc[0]}", 0)
        doc.add_paragraph(
            "Experimental forecast among tracks on the current chart. "
            "New entries are not predicted. No calibrated probabilities are available."
        )
        table = doc.add_table(rows=1, cols=4)
        for cell, name in zip(table.rows[0].cells, ("Rank", "Track", "Artists", "Current rank")):
            cell.text = name
        for row in predictions.itertuples():
            cells = table.add_row().cells
            for cell, value in zip(
                cells, (row.rank, row.track_name, row.artist_names, row.current_rank)
            ):
                cell.text = str(value)
        doc.save(path)
    else:
        raise ValueError("Prediction output must end in .csv or .docx")
