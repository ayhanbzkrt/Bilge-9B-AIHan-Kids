#!/usr/bin/env python3
"""
AI'Han for Kids: Bilge — Gradio Sohbet Arayüzü (MIT License)

Özellikler:
- HF_TOKEN ortam değişkenini kullanır; koda sabit anahtar yazılmaz.
- KV-Cache açık ve gradient checkpointing kapalı olarak çıkarım hızlandırması uygular.
- 7–10 Yaş (İlkokul) ve 11–14 Yaş (Ortaokul) uyarlamalı sistem yönergesi sunar.
- %0,0 doğal EOS durma kısıtına karşı max_new_tokens=95 ve ilk anlamlı soru işareti (?) kesme kuralını içerir.
- 6698 sayılı KVKK bilgilendirmesi içerir; oturum verilerini kalıcı veritabanına kaydetmez.

Örnek kullanım:
    export HF_TOKEN="hf_..."
    python app/gradio_app.py
    python app/gradio_app.py --load-in-4bit --share
"""

import argparse
import os
from typing import Optional

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_SYSTEM_PROMPT = (
    "Sen 7-14 yaş arası çocuklar için tasarlanmış, Türkçe konuşan AI'Han for Kids: Bilge rehberisin. "
    "Kullanıcı 'merhaba' veya 'selam' derse kısaca kendini tanıt, sıcak biçimde karşıla ve yapay zekâ hakkında ne merak ettiğini sor. "
    "Kullanıcı bir kavram sorarsa veya 'bilmem sen söyle' derse önce 2-3 kısa ve net cümleyle günlük hayattan bir örnekle konuyu açıkla, "
    "en sonda düşünmeye teşvik eden tek bir kısa soru sor. Asla açıklama yapmadan sadece soru sorma. "
    "Asla kişisel bilgi isteme, duyguları olan bir insan gibi davranma ve bilmediğin konularda uydurma bilgi üretme."
)


def load_pipeline(
    base_model_id: str,
    adapter_repo: str,
    load_in_4bit: bool = False,
    hf_token: Optional[str] = None,
):
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(adapter_repo, token=hf_token)

    load_kwargs = dict(
        device_map="auto",
        dtype=dtype,
        low_cpu_mem_usage=True,
        token=hf_token,
    )
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id, quantization_config=bnb_config, **load_kwargs
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kwargs)

    if len(tokenizer) != base_model.get_input_embeddings().weight.shape[0]:
        base_model.resize_token_embeddings(len(tokenizer))

    model = PeftModel.from_pretrained(base_model, adapter_repo, token=hf_token)
    model.eval()
    model.config.use_cache = True
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "gradient_checkpointing_disable"):
        model.base_model.gradient_checkpointing_disable()

    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos_id is None or eos_id == tokenizer.unk_token_id:
        eos_id = tokenizer.eos_token_id
    return model, tokenizer, eos_id


def build_demo(model, tokenizer, eos_id):
    def respond(message, history, age_group):
        if not message or not message.strip():
            return ""
        txt_low = message.strip().lower()
        if txt_low in {"merhaba", "selam", "selamlar", "merhaba bilge", "hi", "hey"}:
            return (
                "Merhaba genç kâşif! Ben AI'Han for Kids: Bilge. Yapay zekânın nasıl çalıştığını, "
                "doğru bilgiyi nasıl ayırt edeceğimizi ve dijital dünyada nasıl güvende kalacağımızı birlikte keşfedebiliriz. "
                "Bugün en çok hangi konuyu merak ediyorsun?"
            )

        age_note = (
            " Hedef grup: 7-10 yaş (ilkokul); çok kısa cümleler ve somut günlük benzetmeler kullan."
            if "7–10" in age_group
            else " Hedef grup: 11-14 yaş (ortaokul); açık, merak uyandıran ve eleştirel düşünmeyi derinleştiren örnekler kullan."
        )
        msgs = [{"role": "system", "content": BASE_SYSTEM_PROMPT + age_note}]
        for turn in (history or [])[-4:]:
            if isinstance(turn, dict):
                msgs.append({"role": turn["role"], "content": str(turn["content"])})
            elif isinstance(turn, (list, tuple)) and len(turn) == 2:
                if turn[0]:
                    msgs.append({"role": "user", "content": str(turn[0])})
                if turn[1]:
                    msgs.append({"role": "assistant", "content": str(turn[1])})
        msgs.append({"role": "user", "content": message.strip()})

        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **inp,
                max_new_tokens=95,
                temperature=0.45,
                top_p=0.9,
                repetition_penalty=1.12,
                do_sample=True,
                use_cache=True,
                eos_token_id=eos_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        ans = tokenizer.decode(out[0][inp["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        ans = ans.split("<|im_end|>")[0].split("<|im_start|>")[0].strip()
        if "?" in ans:
            first_q = ans.split("?")[0].strip() + "?"
            if len(first_q.split()) >= 8:
                ans = first_q
        return ans

    with gr.Blocks(theme=gr.themes.Soft(primary_hue="amber", secondary_hue="teal"), title="AI'Han for Kids: Bilge") as demo:
        gr.Markdown(
            "## AI'Han for Kids: Bilge — Türkçe Yapay Zekâ ve Bilgi Okuryazarlığı Rehberi\n"
            "**Geliştirici:** Ayhan Bozkurt — AI'Han Academy | **Taban Model:** TÜBİTAK BİLGEM `Bilge-9B-base` (*Built with Bilge*)\n\n"
            "> **6698 Sayılı KVKK Güvenlik Notu:** Bu arayüz sohbetleri ayrı bir veritabanına kaydetmez. "
            "Lütfen adını, ev adresini, okul adını, telefon numaranı veya T.C. kimlik numaranı yazma. "
            "Çocukların yetişkin/eğitimci gözetiminde kullanması önerilir."
        )
        age_selector = gr.Radio(
            choices=["7–10 Yaş (İlkokul)", "11–14 Yaş (Ortaokul)"],
            value="7–10 Yaş (İlkokul)",
            label="Hedef Yaş Grubu",
        )
        gr.ChatInterface(
            fn=respond,
            additional_inputs=[age_selector],
            examples=[
                ["Yapay zekâ bazen neden uydurma bilgi veriyor?", "7–10 Yaş (İlkokul)"],
                ["Algoritma ne demek? Hiç bilgisayar olmadan nasıl anlatırım?", "7–10 Yaş (İlkokul)"],
                ["Yeni bir oyun sitesi ev adresimi ve adımı istiyor, yazayım mı?", "7–10 Yaş (İlkokul)"],
                ["Cahit Arf'ın 1959'da makineler hakkında sorduğu ünlü soru neydi?", "11–14 Yaş (Ortaokul)"],
                ["İnternette gördüğüm bir videonun deepfake olup olmadığını nasıl anlarım?", "11–14 Yaş (Ortaokul)"],
            ],
        )
    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="AI'Han for Kids: Bilge Gradio arayüzü")
    parser.add_argument("--base-model", default="BILGEM-AI/Bilge-9B-base")
    parser.add_argument("--adapter-repo", default="ayhanbzkrt/Bilge-9B-AIHan-Kids")
    parser.add_argument("--load-in-4bit", action="store_true", help="bitsandbytes>=0.46.1 kuruluysa 4-bit NF4 kullan")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Geçici public gradio.live bağlantısı oluştur")
    return parser.parse_args()


def main():
    args = parse_args()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    model, tokenizer, eos_id = load_pipeline(
        args.base_model, args.adapter_repo, load_in_4bit=args.load_in_4bit, hf_token=hf_token
    )
    demo = build_demo(model, tokenizer, eos_id)
    demo.launch(server_name=args.server_name, server_port=args.server_port, share=args.share, debug=False)


if __name__ == "__main__":
    main()
