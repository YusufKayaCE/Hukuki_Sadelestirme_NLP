"""
Tek bir modeli vLLM ile yükleyip bir sohbet listesini toplu çalıştırır (Colab, Aşama 1: spec S30/S31).

Neden ayrı süreç: Aynı Colab oturumunda birden çok büyük modeli sırayla kullanmak gerekiyor. vLLM, aynı
Python sürecinde modeli kaldırdıktan sonra GPU belleğini güvenilir biçimde bırakmıyor; her model kendi
sürecinde çalışınca süreç bitince bellek kesin boşalır.

Girdi  (jsonl): {"id": str, "mesajlar": [{"role": ..., "content": ...}, ...]}
Çıktı  (jsonl): {"id": str, "ciktilar": [str, ...]}   (düşünme bölümü <think>...</think> atılmış)
               --dusunce-sakla ile ayrıca "dusunceler": [str, ...] (hakem gerekçesini incelemek için)
Çıktı dosyası zaten tamamsa (satır sayısı girdiye eşit) hiçbir şey yapılmaz (kesintiden sonra yeniden çalıştırma).

gpt-oss (harmony biçimi, --harmony): özel tokenler atılmadan üretilir; cevap "final" kanalından, düşünce
"analysis" kanalından alınır. --akil-duzeyi low/medium/high sohbet şablonuna reasoning_effort olarak gider.

Kullanım:
  python vllm_uret.py --model Qwen/Qwen3-32B --quant fp8 --girdi g.jsonl --cikti c.jsonl --n 4 --sicaklik 0.7
                      --max-token 1200 [--dusunme] [--dusunce-sakla]
  python vllm_uret.py --model openai/gpt-oss-120b --harmony --akil-duzeyi high ...
"""
import argparse
import json
import os
import re

_DUSUNCE = re.compile(r"<think>.*?</think>", re.DOTALL)


def dusunceyi_ayir(metin: str) -> tuple:
    """(cevap, düşünce). Kapanmamış düşünce (token sınırında kesilmiş) varsa cevap "" olur."""
    metin = metin or ""
    dusunce = " ".join(m.strip() for m in re.findall(r"<think>(.*?)</think>", metin, re.DOTALL))
    cevap = _DUSUNCE.sub("", metin)
    if "<think>" in cevap:
        return "", (dusunce + " " + cevap.split("<think>", 1)[1]).strip()
    return cevap.strip(), dusunce


_H_FINAL = "<|channel|>final<|message|>"
_H_ANALIZ = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|$)", re.DOTALL)
_H_SON = re.compile(r"<\|(?:return|end|call)\|>.*$", re.DOTALL)


def harmony_ayir(metin: str) -> tuple:
    """gpt-oss harmony çıktısı: (final kanalı, analysis kanalı). Final kanalı yoksa (token sınırında kesilmiş)
    cevap "" olur. Harmony işareti yoksa dusunceyi_ayir'a düşer."""
    metin = metin or ""
    if "<|channel|>" not in metin:
        return dusunceyi_ayir(metin)
    dusunce = " ".join(m.strip() for m in _H_ANALIZ.findall(metin))
    if _H_FINAL not in metin:
        return "", dusunce
    cevap = _H_SON.sub("", metin.rsplit(_H_FINAL, 1)[1])
    return cevap.strip(), dusunce


def dusunceyi_at(metin: str) -> str:
    """<think>...</think> bölümünü atar. Kapanmamış düşünce (token sınırında kesilmiş) varsa "" döner."""
    return dusunceyi_ayir(metin)[0]


def _satir_sayisi(yol: str) -> int:
    if not os.path.exists(yol):
        return 0
    with open(yol, encoding="utf-8") as f:
        return sum(1 for s in f if s.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant", default="", help="'' (bf16), fp8, awq ...")
    ap.add_argument("--girdi", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--sicaklik", type=float, default=0.0)
    ap.add_argument("--max-token", type=int, default=1200)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--gpu-bellek", type=float, default=0.90)
    ap.add_argument("--dusunme", action="store_true", help="Düşünme modunu aç (Qwen3); kapalıysa kapatılır")
    ap.add_argument("--dusunce-sakla", action="store_true", help="Düşünce metnini 'dusunceler' alanına yaz")
    ap.add_argument("--harmony", action="store_true", help="gpt-oss: özel tokenleri koru, final/analysis ayır")
    ap.add_argument("--akil-duzeyi", default="", help="gpt-oss reasoning_effort: low/medium/high")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.girdi, encoding="utf-8") as f:
        satirlar = [json.loads(s) for s in f if s.strip()]
    if _satir_sayisi(args.cikti) == len(satirlar):
        print(f"Zaten tamam: {args.cikti}")
        return

    from vllm import LLM, SamplingParams   # yalnız Colab'da (testler bu dosyayı vLLM'siz içe aktarır)

    kw = dict(model=args.model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_bellek,
              seed=args.seed)
    if args.quant:
        kw["quantization"] = args.quant
    try:
        llm = LLM(**kw, limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0})   # yalnız metin
    except TypeError:
        llm = LLM(**kw)
    tok = llm.get_tokenizer()

    def sohbet(m):
        if args.akil_duzeyi:
            return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                           reasoning_effort=args.akil_duzeyi)
        try:
            return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=args.dusunme)
        except TypeError:
            return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

    sp = SamplingParams(n=args.n, temperature=args.sicaklik, top_p=0.95 if args.sicaklik else 1.0,
                        max_tokens=args.max_token, seed=args.seed, skip_special_tokens=not args.harmony)
    ayir = harmony_ayir if args.harmony else dusunceyi_ayir
    cikti = llm.generate([sohbet(s["mesajlar"]) for s in satirlar], sp)
    os.makedirs(os.path.dirname(os.path.abspath(args.cikti)), exist_ok=True)
    gecici = args.cikti + ".yaziliyor"
    with open(gecici, "w", encoding="utf-8") as f:
        for s, o in zip(satirlar, cikti):
            ayrik = [ayir(c.text) for c in o.outputs]
            satir = {"id": s["id"], "ciktilar": [c for c, _ in ayrik]}
            if args.dusunce_sakla:
                satir["dusunceler"] = [d for _, d in ayrik]
            f.write(json.dumps(satir, ensure_ascii=False) + "\n")
    os.replace(gecici, args.cikti)   # yarım dosya "tamam" sayılmasın
    print(f"Yazıldı: {args.cikti} ({len(satirlar)} satır)")


if __name__ == "__main__":
    main()
