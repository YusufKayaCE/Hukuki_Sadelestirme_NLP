"""17 altın çift (sürüm 1): kanun maddesi ile elle yazılmış sadesi, alanı ve içerdiği terimler.

`data/processed/test_gercek.csv` içindeki `altin_modern` testi bu çiftlerden gelir. Test dondurulmuştur, bu yüzden liste
burada değiştirilmez. İnceleme bazı çiftlerin hükmü değiştirdiğini gösterdi (örneğin haksız tahrikte ceza süreleri
silinmiş); düzeltmeler hukukçu kararından sonra yeni bir sürüm olarak eklenir. Bkz. `scripts/inceleme_listeleri.py`.
"""

# (özgün, sade, alan, terimler)
CIFTLER = [
    ("Sözleşme, tarafların iradelerini karşılıklı ve birbirine uygun olarak açıklamalarıyla kurulur. İrade açıklaması, açık veya örtülü olabilir.",
     "Bir sözleşme, tarafların anlaşma niyetlerini birbirine açıkça veya dolaylı yoldan bildirmesiyle geçerli hale gelir.",
     "borclar", ["irade"]),

    ("Kanunun emredici hükümlerine, ahlaka, kamu düzenine, kişilik haklarına aykırı veya konusu imkânsız olan sözleşmeler kesin olarak hükümsüzdür.",
     "Yasalara, ahlaka, kamu düzenine, kişisel haklara aykırı olan veya yapılması imkânsız olan sözleşmeler tamamen geçersiz sayılır.",
     "borclar", ["hüküm", "kesinleşme"]),

    ("Kusurlu ve hukuka aykırı bir fiille başkasına zarar veren, bu zararı gidermekle yükümlüdür. Zarar verici fiili yasaklayan bir hukuk kuralı bulunmasa bile, ahlaka aykırı bir fiille başkasına kasten zarar veren de zararı gidermekle yükümlüdür.",
     "Kusuruyla hukuka aykırı bir davranış sergileyerek başkasına zarar veren kişi, bu zararı ödemek zorundadır. Doğrudan bir kural olmasa bile ahlaka aykırı davranıp kasten zarar veren kişi de bu zararı tazmin eder.",
     "borclar", ["tazmin"]),

    ("Zarar gören, zararını ve zarar verenin kusurunu ispat etmekle yükümlüdür. Uğranılan zararın miktarı tam olarak ispat edilemiyorsa hâkim, olayların olağan akışını ve zarar görenin aldığı önlemleri göz önünde tutarak, zararın miktarını hakkaniyete uygun olarak belirler.",
     "Zarara uğrayan kişi, hem uğradığı zararı hem de karşı tarafın kusurlu olduğunu kanıtlamak zorundadır. Zararın tam tutarı kanıtlanamıyorsa hâkim, durumun gidişatına göre adil bir tazminat miktarı belirler.",
     "borclar", ["hüküm"]),

    ("Borç hiç veya gereği gibi ifa edilmezse borçlu, kendisine hiçbir kusurun yüklenemeyeceğini ispat etmedikçe, alacaklının bundan doğan zararını gidermekle yükümlüdür.",
     "Borç zamanında veya gereği gibi ödenmezse borçlu, kusursuz olduğunu kanıtlayamadığı sürece alacaklının uğradığı tüm zararı ödemekle yükümlüdür.",
     "borclar", ["ifa", "borçlu", "alacaklı"]),

    ("Muaccel bir borcun borçlusu, alacaklının ihtarıyla temerrüde düşer. Borcun ifa edileceği gün, birlikte belirlenmiş veya sözleşmede saklı tutulan bir hakka dayanılarak taraflardan biri tarafından usulüne uygun bir bildirimle belirlenmişse, bu günün geçmesiyle borçlu temerrüde düşmüş olur.",
     "Ödeme vakti gelen bir borcun borçlusu, alacaklının resmi uyarısıyla gecikmeye düşer. Sözleşmede ödeme günü açıkça kararlaştırılmışsa, o gün geçtiğinde borçlu uyarıya gerek kalmadan kendiliğinden temerrüde düşmüş sayılır.",
     "borclar", ["temerrüt", "borçlu", "alacaklı", "ifa"]),

    ("Kira sözleşmesi, kiraya verenin bir şeyin kullanılmasını veya kullanmayla birlikte ondan yararlanılmasını kiracıya bırakmayı, kiracının da buna karşılık kararlaştırılan kira bedelini ödemeyi üstlendiği sözleşmedir.",
     "Kira sözleşmesi; ev sahibinin mülkün kullanımını kiracıya bırakmayı, kiracının da bunun karşılığında belirlenen kira ücretini ödemeyi kabul ettiği resmi anlaşmadır.",
     "borclar", ["akdi", "edim"]),

    ("Konut ve çatılı işyeri kiralarında kiracı, belirli süreli sözleşmelerin süresinin bitiminden en az on beş gün önce bildirimde bulunmadıkça, sözleşme aynı koşullarla bir yıl için uzatılmış sayılır. Kiraya veren, sözleşme süresinin bitimine dayanarak sözleşmeyi sona erdiremez.",
     "Ev ve dükkan kiralarında kiracı, kira süresi dolmadan en az 15 gün önce çıkacağını yazılı bildirmedikçe sözleşme otomatik olarak 1 yıl uzar. Ev sahibi, sadece kira süresi bitti diye kiracıyı evden çıkaramaz.",
     "borclar", ["fesih", "ihtilaf"]),

    ("Gerek kendisine ve gerek başkasına ait bir hakka yönelmiş, gerçekleşen, gerçekleşmesi veya tekrarı muhakkak olan haksız bir saldırıyı o anda hal ve koşullara göre saldırı ile orantılı biçimde defetmek zorunluluğu ile işlenen fiillerden dolayı faile ceza verilmez.",
     "Bir kişi, kendisine veya başkasına yönelik haksız bir saldırıyı durdurmak için durumun gerektirdiği ölçüde karşı koyarsa ceza almaz. Buna meşru müdafaa hakkı denir.",
     "ceza", ["meşru müdafaa", "beraat"]),

    ("Haksız bir fiilin meydana getirdiği hiddet veya şiddetli elemin etkisi altında suç işleyen kimseye, ağırlaştırılmış müebbet hapis cezası yerine onsekiz yıldan yirmidört yıla ve müebbet hapis cezası yerine oniki yıldan veya sekiz yıldan onbeş yıla kadar hapis cezası verilir.",
     "Haksız bir eylemin yarattığı büyük öfke veya şiddetli üzüntü sebebiyle suç işleyen failin cezası indirilir. Hukukta buna haksız tahrik indirimi denir.",
     "ceza", ["hapis", "tahrik"]),

    ("Taksirle bir insanın ölümüne neden olan kişi, iki yıldan altı yıla kadar hapis cezası ile cezalandırılır. Fiil, birden fazla insanın ölümüne ya da bir veya birden fazla kişinin ölümü ile birlikte bir veya birden fazla kişinin yaralanmasına neden olmuşsa, kişi iki yıldan onbeş yıla kadar hapis cezası ile cezalandırılır.",
     "Dikkatsizlik veya tedbirsizlik sonucu bir kişinin ölümüne sebep olan kimseye 2 yıldan 6 yıla kadar cezaevi cezası verilir. Birden fazla kişinin ölümü veya yaralanması durumunda ceza 15 yıla kadar artırılır.",
     "ceza", ["taksir", "hapis"]),

    ("Bir kimseye onur, şeref ve saygınlığını rencide edebilecek nitelikte somut bir fiil veya olgu isnat eden veya sövmek suretiyle bir kimsenin onur, şeref ve saygınlığına saldıran kişi, üç aydan iki yıla kadar hapis veya adlî para cezası ile cezalandırılır.",
     "Bir kimsenin onurunu zedeleyecek asılsız iddialarda bulunan veya küfrederek saygınlığına saldıran kişi, 3 aydan 2 yıla kadar hapis veya adli para cezasıyla cezalandırılır.",
     "ceza", ["adli para cezası", "hapis"]),

    ("Herkes, haklarını kullanırken ve borçlarını yerine getirirken dürüstlük kurallarına uymak zorundadır. Bir hakkın açıkça kötüye kullanılmasını hukuk düzeni korumaz.",
     "Her birey haklarını kullanırken ve sorumluluklarını yerine getirirken dürüst davranmalıdır. Bir hakkın kötü niyetle başkasına zarar vermek için kullanılmasına yasalar izin vermez.",
     "medeni", ["dürüstlük", "hak"]),

    ("Evlilik birliği, ortak hayatı sürdürmeleri kendilerinden beklenmeyecek derecede temelinden sarsılmış olursa, eşlerden her biri boşanma davası açabilir.",
     "Eşler arasındaki evlilik ilişkisi birlikte yaşamayı imkansız hale getirecek kadar ağır şekilde bozulursa, eşlerden biri boşanma davası açma hakkına sahiptir.",
     "medeni", ["boşanma", "dava"]),

    ("Belirsiz süreli iş sözleşmelerinin feshinden önce durumun diğer tarafa bildirilmesi gerekir. Bildirim şartına uymayan taraf, bildirim süresine ilişkin ücret tutarında tazminat ödemek zorundadır.",
     "Süresi belirsiz iş sözleşmelerini bitirmeden önce diğer tarafa önceden haber verilmelidir. Bu kurala uymayan işçi veya işveren, ihbar tazminatı tutarında para ödemek zorundadır.",
     "is", ["fesih", "tazminat"]),

    ("Ayıplı mal, tüketiciye teslimi anında, taraflarca kararlaştırılmış olan örnek ya da modele uygun olmaması veya objektif olarak sahip olması gereken özellikleri taşımaması nedeniyle sözleşmeye aykırı olan maldır.",
     "Kusurlu veya bozuk mal; teslim edildiği anda sözleşmede vaat edilen özelliklere uymayan, bozuk veya standart nitelikleri taşımayan üründür.",
     "tuketici", ["ayıplı mal"]),

    ("Tüketici, on dört gün içinde herhangi bir gerekçe göstermeksizin ve cezai şart ödemeksizin sözleşmeden cayma hakkına sahiptir.",
     "Tüketici, hiçbir gerekçe belirtmeden ve herhangi bir ceza veya masraf ödemeden 14 gün içerisinde sözleşmeden veya alışverişten vazgeçebilir.",
     "tuketici", ["cayma hakkı", "cezai şart"])
]
