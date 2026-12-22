"""Birleştirme öncesi rol, sonuç, koşul ve dil denetimi. Örnek numarası kullanmaz."""
import re
from .anlam_koruma import kucuk

# Kaynak göstergesi, adayda kabul edilen karşılıklar ve hata türü.
_KORU = (
    (r"salahiyet\w*|yetkileri", r"yetki\w*|salahiyet\w*|yönetim hakkı\w*|başvurabilecekleri", "yetki kaybı"),
    (r"piramit satış\w*", r"piramit satış\w*", "satış türü"),
    (r"iş birliği içinde", r"iş ?birliği (?:içinde|yaparak)|birlikte", "birlikte işlem"),
    (r"pazarlamacılık sözleşmesi", r"pazarlamacılık sözleşmesi\w*", "sözleşme tanımı"),
    (r"sanık\w*", r"sanık\w*|sanığ\w*", "sanık"),
    (r"geçici işçi çalıştıran işveren\w*",r"(?:geçici işçi\w*|kendisini|onu) (?:çalıştıran|istihdam eden|alan) işveren\w*", "işveren niteliği"),
    (r"iddiasıyla|iddiası ile",r"iddia\w*|öne sür\w*|ileri sür\w*|savıyla|söyleyerek","iddia koşulu"),
    (r"ödemeye mahk[uû]m ed\w*",r"ödemeye mahk[uû]m\w*|ödemesine karar\w*|ödemekle yükümlü\w*", "ödeme hükmü"),
    (r"haksız fiil\w*",r"haksız fiil\w*","haksız fiil"),
    (r"yasal temsilci\w*",r"(?:yasal|kanuni|kanunî) temsilci\w*","temsilci niteliği"),
    (r"taksitle satışa ilişkin hükümler\w*",r"taksit(?:le|li) satış(?:a (?:ilişkin|dair))? (?:hüküm|kural)\w*","kaynak hükümler"),
    (r"hak sahib\w*",r"hak sahip\w*|hak sahib\w*|hakkın sahib\w*|hak kazan\w*","hak sahibi"),
    (r"lehine",r"lehine\w*|yararına\w*","lehtar"),
    (r"verilmesi zorunludur",r"zorunlu\w*|gerekir|zorunda\w*|verilmelidir|yükümlü\w*|şarttır","açık zorunluluk"),
    (r"müteselsil\w*",r"müteselsil\w*|zincirleme\w*|birlikte|dayanışma\w*|(?:tamamı|tümü|hepsi)\w*","müteselsil sorumluluk"),
    (r"devlet ödediği",r"devlet\w*","Devletin işlemdeki rolü"),
)
# Olumlu bir karşılığa izin verilir. Yalnız bozucu biçim sonradan geldiyse engelle.
_DEGISIM = (
    (r"başkan olan",r"başkanı olan","başkan sıfatı"),
    (r"şirketin sona erme\w*",r"şirketin bitmesi\w*","şirketin sona ermesi"),
    (r"yükümlülüklerine ilişkin",r"yükümlülüklerine uygun","güvencenin kapsamı"),
    (r"seçilmelerinden",r"seçilmesinden","süre başlangıcı"),
    (r"yapılmışsa|yapılmış ise",r"yapılmış (?!ise\b)","koşul olguya dönüştü"),
    (r"doğabilecek uyuşmazlık\w*",r"(?:ilişkin|dair) uyuşmazlık\w*","olası uyuşmazlık"),
    (r"koşullara uyarlan\w*",r"koşullar uyarlan\w*","uyarlama hedefi"),
    (r"doğrudan.{0,50}(?:dolayısıyla|dolaylı)",r"gerekse? telkin\w*","dolaylı eylem"),
    (r"katılması veya izni",r"katılması veya izin","izin sahibi"),
    (r"hangi tarafa",r"hangi taraf","yükümlü taraf"),
    (r"mahkemece duruşma",r"mahkeme duruşma yapılmaksızın","işlemi yapan makam"),
    (r"başvurulmaksızın",r"başvurmadan","başvuru öznesi"),
    (r"olanağı ümidi",r"olanağı veren","beklenti ile olanak"),
    (r"d[aâ]hil gerekli",r"için gerekli","kapsam amaca dönüştü"),
    (r"mirası reddeden",r"miras reddeden","ret nesnesi"),
    (r"geçirileceği",r"geçileceği","geçirme eylemi"),
    (r"paket tur düzenleyicileri",r"bir paket tur düzenleyicileri","tekil ve çoğul"),
    (r"kaynaklanmamış olması şartıyla",r"engelinin .{0,110}kaynaklanmamışsa","koşulun tamlayanı"),
    (r"yavaşlatan",r"yavaşlayan","eylemin nesnesi"),
    (r"almak suretiyle",r"almak için","araç amaca dönüştü"),
)
def derle(kurallar):
    def ifade(s):
        return re.compile(r"\b(?:"+s+r")\b")
    return tuple((ifade(a),ifade(b),c) for a,b,c in kurallar)


KORU, DEGISIM = derle(_KORU), derle(_DEGISIM)


def riskler(a,b):
    if a==b:
        return []
    x,y=(re.sub(r"[^\w]+"," ",kucuk(t)).strip() for t in (a,b))
    if x==y:
        return []
    neden=[ad for once,sonra,ad in KORU if once.search(x) and not sonra.search(y)]
    neden.extend(ad for once,sonra,ad in DEGISIM
                 if once.search(x) and sonra.search(y) and not sonra.search(x))
    if re.search(r"\bcezalandırılır\w*",x) and re.search(
            r"\b(?:eden|kişi) (?:ağırlaştırılmış|müebbet|\w+ yıl\w*|\d+ yıl\w*).{0,65}hapis(?: cezası)? verilir\b",y):
        neden.append("cezanın muhatabı")
    return neden


def denetle(detaylar):
    sonuc=[]
    for d in detaylar:
        a,b=d["original"],d["output"]
        bulgu=riskler(a,b)
        if bulgu:
            d=dict(d,output=a,status="korundu",reason=" | ".join(bulgu),
                   warnings={},dropped=[],son_koruma=bulgu)
        sonuc.append(d)
    return sonuc
