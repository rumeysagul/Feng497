"""python -m feng497 ve feng497 terminal komutlarının giriş noktası."""

import argparse
from importlib import import_module

COMMANDS = {
    "inspect": ("inspect_data", "Eğitim verisini ve hedef sütununu incele."),
    "plot": ("plot_data", "Eğitim verisinin grafiklerini reports/ altına yaz."),
    "baseline": ("baseline", "Ortalama ve doğrusal regresyon referanslarını karşılaştır."),
    "random-forest": ("random_forest", "Random Forest modelini çapraz doğrulamayla karşılaştır."),
    "gpr": ("gpr", "GPR modellerini aynı doğrulama bölmeleriyle karşılaştır."),
    "train": ("train", "Son modeli eğit, ayrılmış testleri değerlendir ve models/ altına kaydet."),
    "predict": ("predict", "Kaydedilmiş modelle yeni bir geometri için tahmin al."),
    "inspect-composite": ("composite", "Kompozit verisini ve ayrılmış grupları incele."),
    "train-composite": ("train_composite", "Kompozitte ilk hasar yükü modelini eğit ve test et."),
    "predict-composite": ("predict_composite", "Fiber açısıyla kompozitte ilk hasar yükünü tahmin et."),
    "train-fatigue": ("train_fatigue", "İlk yorulma çatlağı modelini S–N verisiyle eğit ve test et."),
    "predict-fatigue": ("predict_fatigue", "Verilen tekrarlı yükte ilk çatlağa kadar çevrim sayısını tahmin et."),
    "train-hole-stress": ("train_hole_stress", "Delik kenarı gerilme dağılımı modelini eğit ve test et."),
    "predict-hole-stress": ("predict_hole_stress", "Delik kenarındaki 360 noktada gerilme dağılımını tahmin et."),
    "inspect-woven": ("woven", "Örgü (plain-weave) veri setini incele ve eğitim/test ayrımını oluştur."),
    "train-woven": ("train_woven", "Örgüde rijitlik, statik ilk çatlak ve yorulma yükü modellerini eğit."),
    "predict-woven": ("predict_woven", "Dört geometri girdisinden örgü rijitliği ve çatlak yüklerini tahmin et."),
    "train-woven-field": ("train_woven_field", "Örgü hücresinin gerilme alanı modelini .npz dosyalarından eğit."),
    "predict-woven-field": ("predict_woven_field", "Dört girdiden örgü hücresinin gerilme alanını tahmin et."),
    "inspect-crack": ("crack", "Crack dataset'ini incele, growth_curves.csv üret (--data-dir ile)."),
    "train-crack": ("train_crack", "Crack growth curve ve forecast modellerini eğit."),
    "train-crack-map": ("train_crack_map", "Crack haritası (hangi elementlerin çatlayacağı) modelini eğit."),
    "predict-crack": ("predict_crack", "Geometri ve yükten crack growth curve ve forecast tahmini."),
    "train-studya": ("train_studya", "Study A verisinden çekme altında lif–reçine ayrılması modelini eğit."),
    "predict-studya": ("predict_studya", "Lif yerleşimi ve gerinimden tam ayrılmış arayüz yüzdesini tahmin et."),
    "inspect-lug": ("lug", "LugCrackGrowth verisini incele ve eğitim/test ayrımını (split.csv) oluştur."),
    "train-lug": ("train_lug", "Lug ilk çatlak, büyüme eğrisi, rijitlik ve forecast modellerini eğit."),
    "train-lug-crack-map": ("train_lug_crack_map", "Lug 3B çatlak haritası modelini crack_growth.npz ile eğit."),
    "predict-lug": ("predict_lug", "Lug tasarımından ilk çatlak, büyüme eğrisi ve forecast tahmini al."),
}
COMMANDS_WITH_ARGS = {
    "predict", "predict-composite", "train-fatigue", "predict-fatigue", "train-hole-stress", "predict-hole-stress",
    "predict-woven", "train-woven-field", "predict-woven-field",
    "inspect-crack", "train-crack-map", "predict-crack", "train-studya", "predict-studya",
    "train-lug-crack-map", "predict-lug",
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="feng497",
        description="Delikli plakada çelik gerilmesi, kompozit ilk hasar, yorulma ömrü ve örgü hücresi tahmini.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, description) in COMMANDS.items():
        commands.add_parser(
            name, help=description, description=description,
            add_help=name not in COMMANDS_WITH_ARGS,
        )
    args, remaining = parser.parse_known_args(argv)
    if args.command not in COMMANDS_WITH_ARGS and remaining:
        parser.error("Tanınmayan argümanlar: " + " ".join(remaining))
    module = import_module("." + COMMANDS[args.command][0], package="feng497")
    if args.command in COMMANDS_WITH_ARGS:
        return module.main(remaining)
    return module.main()


if __name__ == "__main__":
    main()
