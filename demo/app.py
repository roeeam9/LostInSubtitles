"""Live demo: is the Hebrew translation of this subtitle line correct? (Gradio, CPU)"""
import os

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = os.environ.get('MODEL_ID', 'roeeam9/lostinsubtitles-labse')
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).float().eval()
THRESHOLD = getattr(model.config, 'error_threshold', 0.5)

EXAMPLES = [   # lines from the 150-line test set, translated by the cheap LLM
    ['He and madeline are getting a divorce.', 'הוא ומדליין מתחתנים.'],
    ['We became homeless.', 'הפכנו לנתקנים.'],
    ['Some girl you dated in high school, okay?', 'אישה מסוימת שפגשת במבוגרים, בסדר?'],
    ['How much time does she have?', 'כמה זמן יש לה?'],
    ['You should talk to my landlord.', 'אתה צריך לדבר עם בעל הדירה שלי.']]


def error_score(en, he):
    enc = tok(en, he, truncation=True, max_length=128, return_tensors='pt')
    with torch.no_grad():
        return torch.softmax(model(**enc).logits, -1)[0, 1].item()


def check(en, he):
    if not en.strip() or not he.strip():
        return 'Fill in both lines.', None
    score = error_score(en.strip(), he.strip())
    verdict = 'Possible translation error' if score >= THRESHOLD else 'Looks correct'
    return f'## {verdict}\nError score {score:.2f}, flagged from {THRESHOLD:.2f}', score


with gr.Blocks(title='LostInSubtitles') as demo:
    gr.Markdown('# LostInSubtitles\nEnter an English subtitle line and its Hebrew translation. '
                'A small fine-tuned model checks whether the translation looks wrong. '
                '[Code and results](https://github.com/roeeam9/LostInSubtitles)')
    with gr.Row():
        en_box = gr.Textbox(label='English line', lines=2)
        he_box = gr.Textbox(label='Hebrew translation', lines=2, rtl=True)
    button = gr.Button('Check', variant='primary')
    verdict_box = gr.Markdown()
    score_box = gr.Slider(0, 1, label='Error score', interactive=False)
    gr.Examples(EXAMPLES, [en_box, he_box])
    gr.Markdown('It is a filter and not a final judge: on the test set it catches most errors, '
                'but many of the lines it flags are fine. It sees one line, without the scene.')
    button.click(check, [en_box, he_box], [verdict_box, score_box])
    he_box.submit(check, [en_box, he_box], [verdict_box, score_box])

if __name__ == '__main__':
    demo.launch()
