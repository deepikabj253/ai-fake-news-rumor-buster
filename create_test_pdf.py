from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter


pdf_path = "data/whitepaper.pdf"

styles = getSampleStyleSheet()

doc = SimpleDocTemplate(
    pdf_path,
    pagesize=letter
)

story = [
    Paragraph(
        "NovaTech NovaAI Device - Official Whitepaper",
        styles["Title"]
    ),

    Spacer(1, 12),

    Paragraph(
        "NovaTech officially announced the NovaAI Device "
        "on August 1, 2026. The planned public launch date "
        "is December 15, 2026.",
        styles["BodyText"]
    ),

    Spacer(1, 10),

    Paragraph(
        "The product is currently in final validation. "
        "No public launch is planned before December 15, 2026.",
        styles["BodyText"]
    )
]

doc.build(story)

print("Test PDF created:", pdf_path)