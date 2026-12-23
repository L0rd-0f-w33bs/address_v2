# -*- coding: utf-8 -*-
"""G_30: Fast standard-library Vietnamese address parser."""

import re
import time
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import combinations


class Solution:
    """Address parser whose output vocabulary comes from the grader's 3 lists.

    All indices are rebuilt from the supplied lists at runtime.  A compact
    current-2025 ward -> province table is embedded only for province recovery,
    ward/province disambiguation, and fuzzy hallucination rejection; no old
    street database is read.  Standard library only.
    """

    # ------------------------------------------------------------ constants
    _Y_TO_I = dict(zip("yỳýỷỹỵ", "iìíỉĩị"))
    _I_TO_Y = dict(zip("iìíỉĩị", "yỳýỷỹỵ"))
    _CONSONANTS = set("bcdđghklmnpqrstvx")
    _TONE_FIX = None

    _ROLES = ("street", "ward", "province")
    _STRIP_PROVINCE = ("Thành phố", "Tỉnh", "TP.", "TP", "Tp.", "Tp", "T.", "T")
    _STRIP_WARD = ("Phường", "Xã", "Thị trấn", "Đặc khu", "P.", "P", "X.", "X",
                   "TT.", "TT", "F.", "F")
    # No "Số" here: a list entry "Số 63 Nguyễn Chí Thanh" must not become
    # "63 Nguyễn Chí Thanh" (that would swallow a generated house number 63).
    _STRIP_STREET = ("Đường", "Phố", "Ngõ", "Hẻm", "Ngách", "Kiệt")
    _PREFIX_META = {
        _prefs: (
            frozenset(p[0].casefold() for p in _prefs),
            tuple(
                (p, p.casefold(), len(p), p.endswith("."))
                for p in sorted(_prefs, key=len, reverse=True)
            ),
        )
        for _prefs in (_STRIP_PROVINCE, _STRIP_WARD, _STRIP_STREET)
    }

    _CITY_SHORTS = {
        "Hà Nội", "Quảng Ninh", "Bắc Ninh", "Hải Phòng", "Huế",
        "Đà Nẵng", "Đồng Nai", "Hồ Chí Minh", "Cần Thơ",
    }
    _PROVINCE_SHORTS = {
        "Hà Nội", "Cao Bằng", "Tuyên Quang", "Điện Biên", "Lai Châu", "Sơn La",
        "Lào Cai", "Thái Nguyên", "Lạng Sơn", "Quảng Ninh", "Bắc Ninh", "Phú Thọ",
        "Hải Phòng", "Hưng Yên", "Ninh Bình", "Thanh Hóa", "Nghệ An", "Hà Tĩnh",
        "Quảng Trị", "Huế", "Đà Nẵng", "Quảng Ngãi", "Gia Lai", "Khánh Hòa",
        "Đắk Lắk", "Lâm Đồng", "Đồng Nai", "Hồ Chí Minh", "Tây Ninh", "Đồng Tháp",
        "Vĩnh Long", "An Giang", "Cần Thơ", "Cà Mau",
    }

    _PROVINCE_REMOVABLE = {"thành", "thanh", "phố", "pho", "tỉnh", "tinh", "tp", "t"}
    _WARD_REMOVABLE = {
        "phường", "phuong", "xã", "xa", "thị", "thi", "trấn", "tran",
        "đặc", "dac", "khu", "p", "x", "f", "tt",
    }
    _STREET_REMOVABLE = {
        "đường", "duong", "phố", "pho", "ngõ", "ngo", "hẻm", "hem",
        "ngách", "ngach", "kiệt", "kiet", "đ", "ng", "h", "k",
        "số", "so", "nhà", "nha", "lô", "lo", "tổ", "to",
        "thôn", "thon", "ấp", "ap", "xóm", "xom", "bản", "ban",
        "khu", "kp", "tdp", "cụm", "cum",
        # Buildings / floors / rooms / sub-areas
        "tầng", "tang", "lầu", "lau", "phòng", "phong", "căn", "can",
        "hộ", "ho", "chung", "cư", "cu", "cc", "tòa", "toa", "toà",
        "block", "tháp", "thap", "kiot", "ki", "ốt", "ot", "sạp", "sap",
        "gian", "biệt", "biet", "thự", "thu", "bt", "lk", "liền", "lien",
        "kề", "ke", "dãy", "day", "shophouse", "khối", "khoi",
        "tiểu", "tieu", "tk", "kv", "vực", "vuc", "đội", "doi",
        "khóm", "khom", "làng", "lang", "buôn", "buon", "sóc", "soc",
        "chợ", "cho", "kđt", "kdt", "kcn", "kdc",
    }
    _REMOVABLE_TOKENS = _PROVINCE_REMOVABLE | _WARD_REMOVABLE | _STREET_REMOVABLE | {
        "quận", "quan", "huyện", "huyen", "tx",
    }

    _CHAR_PREFIXES_PROV = tuple(sorted({
        "thànhphố", "thanhpho", "tỉnh", "tinh", "tp", "t",
    }, key=len, reverse=True))
    _CHAR_PREFIXES_WARD = tuple(sorted({
        "phường", "phuong", "thịtrấn", "thitran", "đặckhu", "dackhu",
        "thịxã", "thixa", "xã", "xa", "tt", "p", "x", "f",
    }, key=len, reverse=True))
    _CHAR_PREFIXES_STREET = tuple(sorted({
        "đường", "duong", "ngách", "ngach", "kiệt", "kiet",
        "khuphố", "khupho", "sốnhà", "sonha",
        "phố", "pho", "ngõ", "ngo", "hẻm", "hem",
        "thôn", "thon", "xóm", "xom", "bản", "ban", "lô", "lo",
        "ng", "đ", "h", "k",
    }, key=len, reverse=True))
    _SHORT_PREFIXES_PROV = {"tp", "t"}
    _SHORT_PREFIXES_WARD = {"p", "x", "f", "tt"}
    _SHORT_PREFIXES_STREET = {"đ", "h", "k", "ng"}

    @staticmethod
    def _build_prefix_by_ch(prefs, short_prefs):
        by_ch = {}
        for p in prefs:
            pc = p.casefold()
            by_ch.setdefault(pc[0], []).append((pc, len(p), pc in short_prefs))
        return {k: tuple(v) for k, v in by_ch.items()}

    _CHAR_PREFIXES_PROV_BY_CH = _build_prefix_by_ch.__func__(
        _CHAR_PREFIXES_PROV, _SHORT_PREFIXES_PROV)
    _CHAR_PREFIXES_WARD_BY_CH = _build_prefix_by_ch.__func__(
        _CHAR_PREFIXES_WARD, _SHORT_PREFIXES_WARD)
    _CHAR_PREFIXES_STREET_BY_CH = _build_prefix_by_ch.__func__(
        _CHAR_PREFIXES_STREET, _SHORT_PREFIXES_STREET)

    _VN_ASCII_TABLE = str.maketrans(
        "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ",
        "aaaaaaaaaaaaaaaaadeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyy",
    )
    _RE_SPLIT = re.compile(r"[,;]")
    _RE_ALNUM = re.compile(r"[^\W\d_]+|\d+")
    _ADMIN_WARD_MAPS_CACHE = None

    _ACCENT_GUARD_WORDS = {
        "tĩnh", "tịnh", "quán", "quân", "huyền", "xá", "dương",
    }

    _STREET_TYPE_WORDS = {
        "đường", "duong", "phố", "pho", "ngõ", "ngo", "hẻm", "hem",
        "ngách", "ngach", "kiệt", "kiet", "đ", "ng", "h", "k",
    }
    _STRICT_STREET_TYPE_WORDS = {
        "đường", "duong", "phố", "pho", "ngõ", "ngo", "hẻm", "hem",
        "ngách", "ngach", "kiệt", "kiet",
    }
    _WARD_TYPE_WORDS = {
        "phường", "phuong", "xã", "xa", "p", "x", "f", "tt",
        "thị", "thi", "đặc", "dac",
    }

    _VN_NUM_TO_INT = {
        "một": 1, "mot": 1, "hai": 2, "ba": 3, "bốn": 4, "bon": 4,
        "tư": 4, "tu": 4, "năm": 5, "nam": 5, "lăm": 5, "lam": 5,
        "sáu": 6, "sau": 6, "bảy": 7, "bay": 7, "bẩy": 7,
        "tám": 8, "tam": 8, "chín": 9, "chin": 9,
        "mười": 10, "muoi": 10,
        "mười một": 11, "muoi mot": 11, "mười hai": 12, "muoi hai": 12,
        "mười ba": 13, "mười bốn": 14, "mười tư": 14, "mười lăm": 15,
        "mười sáu": 16, "mười bảy": 17, "mười tám": 18, "mười chín": 19,
        "hai mươi": 20, "hai mươi mốt": 21, "hai mươi hai": 22,
        "hai mươi ba": 23, "hai mươi tư": 24, "hai mươi bốn": 24,
        "hai mươi lăm": 25, "hai mươi sáu": 26, "hai mươi bảy": 27,
        "hai mươi tám": 28, "hai mươi chín": 29,
        "ba mươi": 30, "ba mươi mốt": 31,
    }
    _INT_TO_VN_DAY = {
        1: "Một", 2: "Hai", 3: "Ba", 4: "Tư", 5: "Năm", 6: "Sáu",
        7: "Bảy", 8: "Tám", 9: "Chín", 10: "Mười",
        11: "Mười Một", 12: "Mười Hai", 13: "Mười Ba", 14: "Mười Bốn",
        15: "Mười Lăm", 16: "Mười Sáu", 17: "Mười Bảy", 18: "Mười Tám",
        19: "Mười Chín", 20: "Hai Mươi", 21: "Hai Mươi Mốt", 22: "Hai Mươi Hai",
        23: "Hai Mươi Ba", 24: "Hai Mươi Tư", 25: "Hai Mươi Lăm",
        26: "Hai Mươi Sáu", 27: "Hai Mươi Bảy", 28: "Hai Mươi Tám",
        29: "Hai Mươi Chín", 30: "Ba Mươi", 31: "Ba Mươi Mốt",
    }
    _INT_TO_VN_MONTH = {
        1: "Một", 2: "Hai", 3: "Ba", 4: "Tư", 5: "Năm", 6: "Sáu",
        7: "Bảy", 8: "Tám", 9: "Chín", 10: "Mười",
        11: "Mười Một", 12: "Mười Hai",
    }

    _STREET_FUZZY_BUDGET = 40
    # Cooperative per-address budget (seconds) for fuzzy matching ONLY.
    # Exact/Telex/numeric/dedup/initialism lookups never stop on timeout.
    _TIME_BUDGET = 0.03
    # Outer safety deadline for the whole parse.  The fuzzy budget above is
    # tried first; this only limits pathological/exact work at 70 ms.
    _OUTER_TIME_BUDGET = 0.07

    _ADMIN_WARDS = """
Hà Nội	Phường Ba Đình|Phường Ngọc Hà|Phường Giảng Võ|Phường Hoàn Kiếm|Phường Cửa Nam|Phường Phú Thượng|Phường Hồng Hà|Phường Tây Hồ|Phường Bồ Đề|Phường Việt Hưng|Phường Phúc Lợi|Phường Long Biên|Phường Nghĩa Đô|Phường Cầu Giấy|Phường Yên Hòa|Phường Ô Chợ Dừa|Phường Láng|Phường Văn Miếu - Quốc Tử Giám|Phường Kim Liên|Phường Đống Đa|Phường Hai Bà Trưng|Phường Vĩnh Tuy|Phường Bạch Mai|Phường Vĩnh Hưng|Phường Định Công|Phường Tương Mai|Phường Lĩnh Nam|Phường Hoàng Mai|Phường Hoàng Liệt|Phường Yên Sở|Phường Phương Liệt|Phường Khương Đình|Phường Thanh Xuân|Phường Từ Liêm|Phường Thượng Cát|Phường Đông Ngạc|Phường Xuân Đỉnh|Phường Tây Tựu|Phường Phú Diễn|Phường Xuân Phương|Phường Tây Mỗ|Phường Đại Mỗ|Phường Thanh Liệt|Phường Kiến Hưng|Phường Hà Đông|Phường Yên Nghĩa|Phường Phú Lương|Phường Sơn Tây|Phường Tùng Thiện|Phường Dương Nội|Phường Chương Mỹ|Xã Sóc Sơn|Xã Kim Anh|Xã Trung Giã|Xã Đa Phúc|Xã Nội Bài|Xã Đông Anh|Xã Phúc Thịnh|Xã Thư Lâm|Xã Thiên Lộc|Xã Vĩnh Thanh|Xã Phù Đổng|Xã Thuận An|Xã Gia Lâm|Xã Bát Tràng|Xã Thanh Trì|Xã Đại Thanh|Xã Ngọc Hồi|Xã Nam Phù|Xã Yên Xuân|Xã Quang Minh|Xã Yên Lãng|Xã Tiến Thắng|Xã Mê Linh|Xã Đoài Phương|Xã Quảng Oai|Xã Cổ Đô|Xã Minh Châu|Xã Vật Lại|Xã Bất Bạt|Xã Suối Hai|Xã Ba Vì|Xã Yên Bài|Xã Phúc Thọ|Xã Phúc Lộc|Xã Hát Môn|Xã Đan Phượng|Xã Liên Minh|Xã Ô Diên|Xã Hoài Đức|Xã Dương Hòa|Xã Sơn Đồng|Xã An Khánh|Xã Quốc Oai|Xã Kiều Phú|Xã Hưng Đạo|Xã Phú Cát|Xã Thạch Thất|Xã Hạ Bằng|Xã Hòa Lạc|Xã Tây Phương|Xã Phú Nghĩa|Xã Xuân Mai|Xã Quảng Bị|Xã Trần Phú|Xã Hòa Phú|Xã Thanh Oai|Xã Bình Minh|Xã Tam Hưng|Xã Dân Hòa|Xã Thường Tín|Xã Hồng Vân|Xã Thượng Phúc|Xã Chương Dương|Xã Phú Xuyên|Xã Phượng Dực|Xã Chuyên Mỹ|Xã Đại Xuyên|Xã Vân Đình|Xã Ứng Thiên|Xã Ứng Hòa|Xã Hòa Xá|Xã Mỹ Đức|Xã Phúc Sơn|Xã Hồng Sơn|Xã Hương Sơn
Cao Bằng	Phường Thục Phán|Phường Nùng Trí Cao|Phường Tân Giang|Xã Bảo Lâm|Xã Lý Bôn|Xã Nam Quang|Xã Quảng Lâm|Xã Yên Thổ|Xã Bảo Lạc|Xã Cốc Pàng|Xã Cô Ba|Xã Khánh Xuân|Xã Xuân Trường|Xã Hưng Đạo|Xã Huy Giáp|Xã Sơn Lộ|Xã Thông Nông|Xã Cần Yên|Xã Thanh Long|Xã Trường Hà|Xã Lũng Nặm|Xã Tổng Cọt|Xã Hà Quảng|Xã Trà Lĩnh|Xã Quang Hán|Xã Quang Trung|Xã Trùng Khánh|Xã Đình Phong|Xã Đàm Thủy|Xã Đoài Dương|Xã Lý Quốc|Xã Quang Long|Xã Hạ Lang|Xã Vinh Quý|Xã Quảng Uyên|Xã Độc Lập|Xã Hạnh Phúc|Xã Bế Văn Đàn|Xã Phục Hòa|Xã Hòa An|Xã Nam Tuấn|Xã Nguyễn Huệ|Xã Bạch Đằng|Xã Nguyên Bình|Xã Tĩnh Túc|Xã Ca Thành|Xã Minh Tâm|Xã Phan Thanh|Xã Tam Kim|Xã Thành Công|Xã Đông Khê|Xã Canh Tân|Xã Kim Đồng|Xã Minh Khai|Xã Thạch An|Xã Đức Long
Tuyên Quang	Phường Hà Giang 2|Phường Hà Giang 1|Phường Nông Tiến|Phường Minh Xuân|Phường Mỹ Lâm|Phường An Tường|Phường Bình Thuận|Xã Ngọc Đường|Xã Phú Linh|Xã Lũng Cú|Xã Đồng Văn|Xã Sà Phìn|Xã Phố Bảng|Xã Lũng Phìn|Xã Mèo Vạc|Xã Sơn Vĩ|Xã Sủng Máng|Xã Khâu Vai|Xã Tát Ngà|Xã Niêm Sơn|Xã Yên Minh|Xã Thắng Mố|Xã Bạch Đích|Xã Mậu Duệ|Xã Ngọc Long|Xã Đường Thượng|Xã Du Già|Xã Quản Bạ|Xã Cán Tỷ|Xã Nghĩa Thuận|Xã Tùng Vài|Xã Lùng Tám|Xã Vị Xuyên|Xã Minh Tân|Xã Thuận Hòa|Xã Tùng Bá|Xã Thanh Thủy|Xã Lao Chải|Xã Cao Bồ|Xã Thượng Sơn|Xã Việt Lâm|Xã Linh Hồ|Xã Bạch Ngọc|Xã Minh Sơn|Xã Giáp Trung|Xã Bắc Mê|Xã Minh Ngọc|Xã Yên Cường|Xã Đường Hồng|Xã Hoàng Su Phì|Xã Bản Máy|Xã Thàng Tín|Xã Tân Tiến|Xã Pờ Ly Ngài|Xã Nậm Dịch|Xã Hồ Thầu|Xã Thông Nguyên|Xã Pà Vầy Sủ|Xã Xín Mần|Xã Trung Thịnh|Xã Nấm Dẩn|Xã Quảng Nguyên|Xã Khuôn Lùng|Xã Bắc Quang|Xã Vĩnh Tuy|Xã Đồng Tâm|Xã Tân Quang|Xã Bằng Hành|Xã Liên Hiệp|Xã Hùng An|Xã Đồng Yên|Xã Tiên Nguyên|Xã Yên Thành|Xã Quang Bình|Xã Tân Trịnh|Xã Bằng Lang|Xã Xuân Giang|Xã Tiên Yên|Xã Nà Hang|Xã Thượng Nông|Xã Côn Lôn|Xã Yên Hoa|Xã Hồng Thái|Xã Lâm Bình|Xã Thượng Lâm|Xã Chiêm Hóa|Xã Bình An|Xã Minh Quang|Xã Trung Hà|Xã Tân Mỹ|Xã Yên Lập|Xã Tân An|Xã Kiên Đài|Xã Kim Bình|Xã Hòa An|Xã Tri Phú|Xã Yên Nguyên|Xã Hàm Yên|Xã Bạch Xa|Xã Phù Lưu|Xã Yên Phú|Xã Bình Xa|Xã Thái Sơn|Xã Thái Hòa|Xã Hùng Đức|Xã Lực Hành|Xã Kiến Thiết|Xã Xuân Vân|Xã Hùng Lợi|Xã Trung Sơn|Xã Tân Long|Xã Yên Sơn|Xã Thái Bình|Xã Nhữ Khê|Xã Sơn Dương|Xã Tân Trào|Xã Bình Ca|Xã Minh Thanh|Xã Đông Thọ|Xã Tân Thanh|Xã Hồng Sơn|Xã Phú Lương|Xã Sơn Thủy|Xã Trường Sinh
Điện Biên	Phường Điện Biên Phủ|Phường Mường Lay|Phường Mường Thanh|Xã Sín Thầu|Xã Mường Nhé|Xã Nậm Kè|Xã Mường Toong|Xã Quảng Lâm|Xã Mường Chà|Xã Nà Hỳ|Xã Na Sang|Xã Chà Tở|Xã Nà Bủng|Xã Mường Tùng|Xã Pa Ham|Xã Nậm Nèn|Xã Si Pa Phìn|Xã Mường Pồn|Xã Na Son|Xã Xa Dung|Xã Mường Luân|Xã Tủa Chùa|Xã Tủa Thàng|Xã Sín Chải|Xã Sính Phình|Xã Sáng Nhè|Xã Tuần Giáo|Xã Mường Ảng|Xã Pú Nhung|Xã Mường Mùn|Xã Chiềng Sinh|Xã Quài Tở|Xã Búng Lao|Xã Mường Lạn|Xã Nà Tấu|Xã Mường Phăng|Xã Thanh Nưa|Xã Thanh Yên|Xã Thanh An|Xã Sam Mứn|Xã Núa Ngam|Xã Mường Nhà|Xã Pu Nhi|Xã Phình Giàng|Xã Tìa Dình
Lai Châu	Phường Đoàn Kết|Phường Tân Phong|Xã Bình Lư|Xã Sin Suối Hồ|Xã Tả Lèng|Xã Bản Bo|Xã Khun Há|Xã Bum Tở|Xã Nậm Hàng|Xã Thu Lũm|Xã Pa Ủ|Xã Mường Tè|Xã Mù Cả|Xã Hua Bum|Xã Tà Tổng|Xã Bum Nưa|Xã Mường Mô|Xã Sìn Hồ|Xã Lê Lợi|Xã Pa Tần|Xã Hồng Thu|Xã Nậm Tăm|Xã Tủa Sín Chải|Xã Pu Sam Cáp|Xã Nậm Mạ|Xã Nậm Cuổi|Xã Phong Thổ|Xã Sì Lở Lầu|Xã Dào San|Xã Khổng Lào|Xã Than Uyên|Xã Tân Uyên|Xã Mường Khoa|Xã Nậm Sỏ|Xã Pắc Ta|Xã Mường Than|Xã Mường Kim|Xã Khoen On
Sơn La	Phường Tô Hiệu|Phường Chiềng An|Phường Chiềng Cơi|Phường Chiềng Sinh|Phường Mộc Sơn|Phường Mộc Châu|Phường Thảo Nguyên|Phường Vân Sơn|Xã Mường Chiên|Xã Mường Giôn|Xã Quỳnh Nhai|Xã Mường Sại|Xã Thuận Châu|Xã Bình Thuận|Xã Mường É|Xã Chiềng La|Xã Mường Khiêng|Xã Mường Bám|Xã Long Hẹ|Xã Co Mạ|Xã Nậm Lầu|Xã Muổi Nọi|Xã Mường La|Xã Chiềng Lao|Xã Ngọc Chiến|Xã Mường Bú|Xã Chiềng Hoa|Xã Bắc Yên|Xã Xím Vàng|Xã Tà Xùa|Xã Pắc Ngà|Xã Tạ Khoa|Xã Chiềng Sại|Xã Suối Tọ|Xã Mường Cơi|Xã Phù Yên|Xã Gia Phù|Xã Mường Bang|Xã Tường Hạ|Xã Kim Bon|Xã Tân Phong|Xã Chiềng Sơn|Xã Tân Yên|Xã Đoàn Kết|Xã Song Khủa|Xã Tô Múa|Xã Lóng Sập|Xã Vân Hồ|Xã Xuân Nha|Xã Yên Châu|Xã Chiềng Hặc|Xã Yên Sơn|Xã Lóng Phiêng|Xã Phiêng Khoài|Xã Mai Sơn|Xã Chiềng Sung|Xã Mường Chanh|Xã Chiềng Mung|Xã Chiềng Mai|Xã Tà Hộc|Xã Phiêng Cằm|Xã Phiêng Pằn|Xã Sông Mã|Xã Bó Sinh|Xã Mường Lầm|Xã Nậm Ty|Xã Chiềng Sơ|Xã Chiềng Khoong|Xã Huổi Một|Xã Mường Hung|Xã Chiềng Khương|Xã Púng Bánh|Xã Sốp Cộp|Xã Mường Lèo|Xã Mường Lạn
Lào Cai	Phường Lào Cai|Phường Cam Đường|Phường Sa Pa|Phường Yên Bái|Phường Nam Cường|Phường Văn Phú|Phường Nghĩa Lộ|Phường Âu Lâu|Phường Trung Tâm|Phường Cầu Thia|Xã Hợp Thành|Xã Bát Xát|Xã A Mú Sung|Xã Trịnh Tường|Xã Y Tý|Xã Dền Sáng|Xã Bản Xèo|Xã Mường Hum|Xã Cốc San|Xã Pha Long|Xã Mường Khương|Xã Cao Sơn|Xã Bản Lầu|Xã Si Ma Cai|Xã Sín Chéng|Xã Bắc Hà|Xã Tả Củ Tỷ|Xã Lùng Phình|Xã Bản Liền|Xã Bảo Nhai|Xã Cốc Lầu|Xã Phong Hải|Xã Bảo Thắng|Xã Tằng Loỏng|Xã Gia Phú|Xã Xuân Quang|Xã Bảo Yên|Xã Nghĩa Đô|Xã Xuân Hòa|Xã Thượng Hà|Xã Bảo Hà|Xã Phúc Khánh|Xã Ngũ Chỉ Sơn|Xã Tả Phìn|Xã Tả Van|Xã Mường Bo|Xã Bản Hồ|Xã Võ Lao|Xã Nậm Chày|Xã Văn Bàn|Xã Nậm Xé|Xã Chiềng Ken|Xã Khánh Yên|Xã Dương Quỳ|Xã Minh Lương|Xã Lục Yên|Xã Lâm Thượng|Xã Tân Lĩnh|Xã Khánh Hòa|Xã Mường Lai|Xã Phúc Lợi|Xã Mậu A|Xã Lâm Giang|Xã Châu Quế|Xã Đông Cuông|Xã Phong Dụ Hạ|Xã Phong Dụ Thượng|Xã Tân Hợp|Xã Xuân Ái|Xã Mỏ Vàng|Xã Mù Cang Chải|Xã Nậm Có|Xã Khao Mang|Xã Lao Chải|Xã Chế Tạo|Xã Púng Luông|Xã Trấn Yên|Xã Quy Mông|Xã Lương Thịnh|Xã Việt Hồng|Xã Hưng Khánh|Xã Hạnh Phúc|Xã Tà Xi Láng|Xã Trạm Tấu|Xã Phình Hồ|Xã Tú Lệ|Xã Gia Hội|Xã Sơn Lương|Xã Liên Sơn|Xã Văn Chấn|Xã Cát Thịnh|Xã Chấn Thịnh|Xã Thượng Bằng La|Xã Nghĩa Tâm|Xã Yên Bình|Xã Thác Bà|Xã Cảm Nhân|Xã Yên Thành|Xã Bảo Ái
Thái Nguyên	Phường Đức Xuân|Phường Bắc Kạn|Phường Phan Đình Phùng|Phường Quyết Thắng|Phường Gia Sàng|Phường Quan Triều|Phường Tích Lương|Phường Sông Công|Phường Bách Quang|Phường Bá Xuyên|Phường Linh Sơn|Phường Phúc Thuận|Phường Phổ Yên|Phường Vạn Xuân|Phường Trung Thành|Xã Phong Quang|Xã Bằng Thành|Xã Cao Minh|Xã Nghiên Loan|Xã Phúc Lộc|Xã Ba Bể|Xã Chợ Rã|Xã Thượng Minh|Xã Đồng Phúc|Xã Nà Phặc|Xã Bằng Vân|Xã Ngân Sơn|Xã Thượng Quan|Xã Hiệp Lực|Xã Phủ Thông|Xã Vĩnh Thông|Xã Cẩm Giàng|Xã Bạch Thông|Xã Chợ Đồn|Xã Nam Cường|Xã Quảng Bạch|Xã Yên Thịnh|Xã Nghĩa Tá|Xã Yên Phong|Xã Chợ Mới|Xã Thanh Mai|Xã Tân Kỳ|Xã Thanh Thịnh|Xã Yên Bình|Xã Văn Lang|Xã Cường Lợi|Xã Na Rì|Xã Trần Phú|Xã Côn Minh|Xã Xuân Dương|Xã Đại Phúc|Xã Tân Cương|Xã Lam Vỹ|Xã Kim Phượng|Xã Phượng Tiến|Xã Định Hoá|Xã Trung Hội|Xã Bình Yên|Xã Phú Đình|Xã Bình Thành|Xã Phú Lương|Xã Yên Trạch|Xã Hợp Thành|Xã Vô Tranh|Xã Trại Cau|Xã Văn Lăng|Xã Quang Sơn|Xã Văn Hán|Xã Đồng Hỷ|Xã Nam Hòa|Xã Võ Nhai|Xã Sảng Mộc|Xã Nghinh Tường|Xã Thần Sa|Xã La Hiên|Xã Tràng Xá|Xã Dân Tiến|Xã Phú Xuyên|Xã Đức Lương|Xã Phú Lạc|Xã Phú Thịnh|Xã An Khánh|Xã La Bằng|Xã Đại Từ|Xã Vạn Phú|Xã Quân Chu|Xã Thành Công|Xã Phú Bình|Xã Tân Khánh|Xã Tân Thành|Xã Điềm Thụy|Xã Kha Sơn
Lạng Sơn	Phường Đông Kinh|Phường Lương Văn Tri|Phường Tam Thanh|Phường Kỳ Lừa|Xã Đoàn Kết|Xã Quốc Khánh|Xã Tân Tiến|Xã Kháng Chiến|Xã Thất Khê|Xã Tràng Định|Xã Quốc Việt|Xã Hoa Thám|Xã Quý Hòa|Xã Hồng Phong|Xã Thiện Hòa|Xã Thiện Thuật|Xã Thiện Long|Xã Bình Gia|Xã Tân Văn|Xã Na Sầm|Xã Thụy Hùng|Xã Hội Hoan|Xã Văn Lãng|Xã Hoàng Văn Thụ|Xã Đồng Đăng|Xã Ba Sơn|Xã Cao Lộc|Xã Công Sơn|Xã Văn Quan|Xã Điềm He|Xã Khánh Khê|Xã Yên Phúc|Xã Tri Lễ|Xã Tân Đoàn|Xã Bắc Sơn|Xã Tân Tri|Xã Hưng Vũ|Xã Vũ Lễ|Xã Vũ Lăng|Xã Nhất Hòa|Xã Hữu Lũng|Xã Yên Bình|Xã Hữu Liên|Xã Vân Nham|Xã Cai Kinh|Xã Thiện Tân|Xã Tân Thành|Xã Tuấn Sơn|Xã Chi Lăng|Xã Bằng Mạc|Xã Chiến Thắng|Xã Nhân Lý|Xã Vạn Linh|Xã Quan Sơn|Xã Na Dương|Xã Lộc Bình|Xã Mẫu Sơn|Xã Khuất Xá|Xã Thống Nhất|Xã Lợi Bác|Xã Xuân Dương|Xã Đình Lập|Xã Thái Bình|Xã Kiên Mộc|Xã Châu Sơn
Quảng Ninh	Phường Hà Tu|Phường Cao Xanh|Phường Việt Hưng|Phường Bãi Cháy|Phường Hà Lầm|Phường Hồng Gai|Phường Hạ Long|Phường Tuần Châu|Phường Móng Cái 2|Phường Móng Cái 1|Phường Móng Cái 3|Phường Mông Dương|Phường Quang Hanh|Phường Cửa Ông|Phường Cẩm Phả|Phường Uông Bí|Phường Vàng Danh|Phường Yên Tử|Phường Hoành Bồ|Phường Mạo Khê|Phường Bình Khê|Phường An Sinh|Phường Đông Triều|Phường Hoàng Quế|Phường Quảng Yên|Phường Đông Mai|Phường Hiệp Hòa|Phường Hà An|Phường Liên Hòa|Phường Phong Cốc|Xã Hải Sơn|Xã Hải Ninh|Xã Vĩnh Thực|Xã Hải Hòa|Xã Bình Liêu|Xã Hoành Mô|Xã Lục Hồn|Xã Tiên Yên|Xã Điền Xá|Xã Đông Ngũ|Xã Hải Lạng|Xã Đầm Hà|Xã Quảng Tân|Xã Quảng Hà|Xã Quảng Đức|Xã Đường Hoa|Xã Cái Chiên|Xã Ba Chẽ|Xã Kỳ Thượng|Xã Lương Minh|Xã Quảng La|Xã Thống Nhất|Đặc khu Vân Đồn|Đặc khu Cô Tô
Bắc Ninh	Phường Bắc Giang|Phường Đa Mai|Phường Chũ|Phường Phượng Sơn|Phường Yên Dũng|Phường Tân An|Phường Tiền Phong|Phường Tân Tiến|Phường Cảnh Thụy|Phường Tự Lạn|Phường Việt Yên|Phường Nếnh|Phường Vân Hà|Phường Vũ Ninh|Phường Kinh Bắc|Phường Võ Cường|Phường Quế Võ|Phường Nhân Hòa|Phường Phương Liễu|Phường Nam Sơn|Phường Bồng Lai|Phường Đào Viên|Phường Hạp Lĩnh|Phường Từ Sơn|Phường Tam Sơn|Phường Phù Khê|Phường Đồng Nguyên|Phường Thuận Thành|Phường Mão Điền|Phường Trí Quả|Phường Trạm Lộ|Phường Song Liễu|Phường Ninh Xá|Xã Xuân Lương|Xã Tam Tiến|Xã Đồng Kỳ|Xã Yên Thế|Phường Bố Hạ|Xã Nhã Nam|Xã Phúc Hòa|Xã Quang Trung|Xã Tân Yên|Xã Ngọc Thiện|Phường Lạng Giang|Xã Tiên Lục|Phường Kép|Xã Mỹ Thái|Xã Tân Dĩnh|Phường Lục Nam|Xã Đông Phú|Xã Bảo Đài|Xã Nghĩa Phương|Xã Trường Sơn|Xã Lục Sơn|Xã Bắc Lũng|Xã Cẩm Lý|Xã Tân Sơn|Xã Sa Lý|Xã Biên Sơn|Xã Sơn Hải|Xã Kiên Lao|Xã Biển Động|Xã Lục Ngạn|Xã Đèo Gia|Xã Nam Dương|Xã Sơn Động|Xã Tây Yên Tử|Xã Vân Sơn|Xã Đại Sơn|Xã Yên Định|Xã An Lạc|Xã Tuấn Đạo|Xã Dương Hưu|Xã Đồng Việt|Xã Hoàng Vân|Phường Hiệp Hoà|Xã Hợp Thịnh|Xã Xuân Cẩm|Phường Yên Phong|Xã Tam Giang|Xã Yên Trung|Xã Tam Đa|Xã Văn Môn|Phường Phù Lãng|Phường Chi Lăng|Phường Tiên Du|Xã Liên Bão|Xã Đại Đồng|Xã Tân Chi|Xã Phật Tích|Phường Gia Bình|Xã Cao Đức|Xã Đại Lai|Phường Nhân Thắng|Xã Đông Cứu|Phường Lương Tài|Xã Trung Kênh|Xã Trung Chính|Xã Lâm Thao
Phú Thọ	Phường Tân Hòa|Phường Hòa Bình|Phường Thống Nhất|Phường Kỳ Sơn|Phường Nông Trang|Phường Việt Trì|Phường Thanh Miếu|Phường Vân Phú|Phường Phú Thọ|Phường Âu Cơ|Phường Phong Châu|Phường Vĩnh Yên|Phường Vĩnh Phúc|Phường Phúc Yên|Phường Xuân Hòa|Xã Đà Bắc|Xã Đức Nhàn|Xã Tân Pheo|Xã Quy Đức|Xã Cao Sơn|Xã Tiền Phong|Xã Thịnh Minh|Xã Lương Sơn|Xã Liên Sơn|Xã Kim Bôi|Xã Nật Sơn|Xã Mường Động|Xã Cao Dương|Xã Hợp Kim|Xã Dũng Tiến|Xã Cao Phong|Xã Thung Nai|Xã Mường Thàng|Xã Tân Lạc|Xã Mường Hoa|Xã Vân Sơn|Xã Mường Bi|Xã Toàn Thắng|Xã Mai Châu|Xã Tân Mai|Xã Pà Cò|Xã Bao La|Xã Mai Hạ|Xã Lạc Sơn|Xã Mường Vang|Xã Nhân Nghĩa|Xã Thượng Cốc|Xã Yên Phú|Xã Quyết Thắng|Xã Ngọc Sơn|Xã Đại Đồng|Xã Yên Thủy|Xã Lạc Lương|Xã Yên Trị|Xã Lạc Thủy|Xã An Nghĩa|Xã An Bình|Xã Đoan Hùng|Xã Bằng Luân|Xã Chí Đám|Xã Tây Cốc|Xã Chân Mộng|Xã Hạ Hòa|Xã Đan Thượng|Xã Hiền Lương|Xã Yên Kỳ|Xã Văn Lang|Xã Vĩnh Chân|Xã Thanh Ba|Xã Quảng Yên|Xã Hoàng Cương|Xã Đông Thành|Xã Chí Tiên|Xã Liên Minh|Xã Phù Ninh|Xã Phú Mỹ|Xã Trạm Thản|Xã Dân Chủ|Xã Bình Phú|Xã Yên Lập|Xã Sơn Lương|Xã Xuân Viên|Xã Trung Sơn|Xã Thượng Long|Xã Minh Hòa|Xã Cẩm Khê|Xã Tiên Lương|Xã Vân Bán|Xã Phú Khê|Xã Hùng Việt|Xã Đồng Lương|Xã Tam Nông|Xã Hiền Quan|Xã Vạn Xuân|Xã Thọ Văn|Xã Lâm Thao|Xã Xuân Lũng|Xã Hy Cương|Xã Phùng Nguyên|Xã Bản Nguyên|Xã Thanh Sơn|Xã Thu Cúc|Xã Lai Đồng|Xã Tân Sơn|Xã Võ Miếu|Xã Xuân Đài|Xã Minh Đài|Xã Văn Miếu|Xã Cự Đồng|Xã Long Cốc|Xã Hương Cần|Xã Khả Cửu|Xã Yên Sơn|Xã Đào Xá|Xã Thanh Thủy|Xã Tu Vũ|Xã Lập Thạch|Xã Hợp Lý|Xã Yên Lãng|Xã Hải Lựu|Xã Thái Hòa|Xã Liên Hòa|Xã Tam Sơn|Xã Tiên Lữ|Xã Sông Lô|Xã Sơn Đông|Xã Tam Dương|Xã Tam Dương Bắc|Xã Hoàng An|Xã Hội Thịnh|Xã Tam Đảo|Xã Đạo Trù|Xã Đại Đình|Xã Bình Nguyên|Xã Bình Tuyền|Xã Bình Xuyên|Xã Xuân Lãng|Xã Yên Lạc|Xã Tề Lỗ|Xã Tam Hồng|Xã Nguyệt Đức|Xã Liên Châu|Xã Vĩnh Tường|Xã Vĩnh An|Xã Vĩnh Hưng|Xã Vĩnh Thành|Xã Thổ Tang|Xã Vĩnh Phú
Hải Phòng	Phường Thành Đông|Phường Hải Dương|Phường Lê Thanh Nghị|Phường Tân Hưng|Phường Việt Hòa|Phường Chí Linh|Phường Chu Văn An|Phường Nguyễn Trãi|Phường Trần Hưng Đạo|Phường Trần Nhân Tông|Phường Lê Đại Hành|Phường Ái Quốc|Phường Kinh Môn|Phường Bắc An Phụ|Phường Nhị Chiểu|Phường Phạm Sư Mạnh|Phường Trần Liễu|Phường Nguyễn Đại Năng|Phường Nam Đồng|Phường Tứ Minh|Phường Thạch Khôi|Phường Hồng Bàng|Phường Ngô Quyền|Phường Gia Viên|Phường Lê Chân|Phường An Biên|Phường Đông Hải|Phường Hải An|Phường Kiến An|Phường Phù Liễn|Phường Đồ Sơn|Phường Bạch Đằng|Phường Lưu Kiếm|Phường Lê Ích Mộc|Phường Hòa Bình|Phường Nam Triệu|Phường Thiên Hương|Phường Thủy Nguyên|Phường An Dương|Phường An Phong|Phường Hồng An|Phường An Hải|Phường Hưng Đạo|Phường Dương Kinh|Phường Nam Đồ Sơn|Xã Nam Sách|Xã Hợp Tiến|Xã Trần Phú|Xã Thái Tân|Xã An Phú|Xã Nam An Phụ|Xã Phú Thái|Xã Lai Khê|Xã An Thành|Xã Kim Thành|Xã Thanh Hà|Xã Hà Bắc|Xã Hà Nam|Xã Hà Tây|Xã Hà Đông|Xã Cẩm Giang|Xã Cẩm Giàng|Xã Tuệ Tĩnh|Xã Mao Điền|Xã Kẻ Sặt|Xã Bình Giang|Xã Đường An|Xã Thượng Hồng|Xã Gia Lộc|Xã Yết Kiêu|Xã Gia Phúc|Xã Trường Tân|Xã Tứ Kỳ|Xã Đại Sơn|Xã Tân Kỳ|Xã Chí Minh|Xã Lạc Phượng|Xã Nguyên Giáp|Xã Vĩnh Lại|Xã Tân An|Xã Ninh Giang|Xã Hồng Châu|Xã Khúc Thừa Dụ|Xã Thanh Miện|Xã Nguyễn Lương Bằng|Xã Bắc Thanh Miện|Xã Hải Hưng|Xã Nam Thanh Miện|Xã Việt Khê|Xã An Lão|Xã An Trường|Xã An Quang|Xã An Khánh|Xã An Hưng|Xã Kiến Thụy|Xã Nghi Dương|Xã Kiến Minh|Xã Kiến Hưng|Xã Kiến Hải|Xã Tiên Lãng|Xã Quyết Thắng|Xã Tân Minh|Xã Tiên Minh|Xã Chấn Hưng|Xã Hùng Thắng|Xã Vĩnh Bảo|Xã Vĩnh Thịnh|Xã Vĩnh Thuận|Xã Vĩnh Hòa|Xã Vĩnh Hải|Xã Vĩnh Am|Xã Nguyễn Bỉnh Khiêm|Đặc khu Cát Hải|Đặc khu Bạch Long Vĩ
Hưng Yên	Phường Phố Hiến|Phường Hồng Châu|Phường Sơn Nam|Phường Mỹ Hào|Phường Thượng Hồng|Phường Đường Hào|Phường Trần Hưng Đạo|Phường Trần Lãm|Phường Vũ Phúc|Phường Trà Lý|Phường Thái Bình|Xã Tân Hưng|Xã Lạc Đạo|Xã Đại Đồng|Xã Như Quỳnh|Xã Văn Giang|Xã Phụng Công|Xã Nghĩa Trụ|Xã Mễ Sở|Xã Nguyễn Văn Linh|Xã Hoàn Long|Xã Yên Mỹ|Xã Việt Yên|Xã Ân Thi|Xã Phạm Ngũ Lão|Xã Xuân Trúc|Xã Nguyễn Trãi|Xã Hồng Quang|Xã Khoái Châu|Xã Triệu Việt Vương|Xã Việt Tiến|Xã Châu Ninh|Xã Chí Minh|Xã Lương Bằng|Xã Nghĩa Dân|Xã Đức Hợp|Xã Hiệp Cường|Xã Hoàng Hoa Thám|Xã Tiên Hoa|Xã Tiên Lữ|Xã Quang Hưng|Xã Đoàn Đào|Xã Tiên Tiến|Xã Tống Trân|Xã Quỳnh Phụ|Xã A Sào|Xã Minh Thọ|Xã Ngọc Lâm|Xã Phụ Dực|Xã Đồng Bằng|Xã Nguyễn Du|Xã Quỳnh An|Xã Tân Tiến|Xã Hưng Hà|Xã Ngự Thiên|Xã Long Hưng|Xã Diên Hà|Xã Thần Khê|Xã Tiên La|Xã Lê Quý Đôn|Xã Hồng Minh|Xã Đông Hưng|Xã Bắc Đông Hưng|Xã Bắc Tiên Hưng|Xã Đông Tiên Hưng|Xã Bắc Đông Quan|Xã Tiên Hưng|Xã Nam Tiên Hưng|Xã Nam Đông Hưng|Xã Đông Quan|Xã Thái Thụy|Xã Tây Thụy Anh|Xã Bắc Thụy Anh|Xã Đông Thụy Anh|Xã Thụy Anh|Xã Nam Thụy Anh|Xã Bắc Thái Ninh|Xã Tây Thái Ninh|Xã Thái Ninh|Xã Đông Thái Ninh|Xã Nam Thái Ninh|Xã Tiền Hải|Xã Đông Tiền Hải|Xã Đồng Châu|Xã Ái Quốc|Xã Tây Tiền Hải|Xã Nam Cường|Xã Nam Tiền Hải|Xã Hưng Phú|Xã Kiến Xương|Xã Trà Giang|Xã Bình Nguyên|Xã Lê Lợi|Xã Quang Lịch|Xã Vũ Quý|Xã Hồng Vũ|Xã Bình Thanh|Xã Bình Định|Xã Vũ Thư|Xã Vạn Xuân|Xã Thư Trì|Xã Tân Thuận|Xã Thư Vũ|Xã Vũ Tiên
Ninh Bình	Phường Phủ Lý|Phường Phù Vân|Phường Châu Sơn|Phường Duy Tiên|Phường Duy Tân|Phường Duy Hà|Phường Đồng Văn|Phường Tiên Sơn|Phường Hà Nam|Phường Kim Bảng|Phường Lê Hồ|Phường Nguyễn Uý|Phường Kim Thanh|Phường Tam Chúc|Phường Lý Thường Kiệt|Phường Liêm Tuyền|Phường Nam Định|Phường Thiên Trường|Phường Đông A|Phường Thành Nam|Phường Mỹ Lộc|Phường Trường Thi|Phường Vị Khê|Phường Hồng Quang|Phường Hoa Lư|Phường Nam Hoa Lư|Phường Tam Điệp|Phường Trung Sơn|Phường Yên Sơn|Phường Tây Hoa Lư|Phường Đông Hoa Lư|Phường Yên Thắng|Xã Liêm Hà|Xã Tân Thanh|Xã Thanh Bình|Xã Thanh Lâm|Xã Thanh Liêm|Xã Bình Mỹ|Xã Bình Lục|Xã Bình Giang|Xã Bình An|Xã Bình Sơn|Xã Lý Nhân|Xã Bắc Lý|Xã Nam Xang|Xã Trần Thương|Xã Vĩnh Trụ|Xã Nhân Hà|Xã Nam Lý|Xã Vụ Bản|Xã Minh Tân|Xã Hiển Khánh|Xã Liên Minh|Xã Ý Yên|Xã Tân Minh|Xã Phong Doanh|Xã Vũ Dương|Xã Vạn Thắng|Xã Yên Cường|Xã Yên Đồng|Xã Nghĩa Hưng|Xã Rạng Đông|Xã Đồng Thịnh|Xã Nghĩa Sơn|Xã Hồng Phong|Xã Quỹ Nhất|Xã Nghĩa Lâm|Xã Nam Trực|Xã Nam Hồng|Xã Nam Ninh|Xã Nam Minh|Xã Nam Đồng|Xã Cổ Lễ|Xã Ninh Giang|Xã Trực Ninh|Xã Cát Thành|Xã Quang Hưng|Xã Minh Thái|Xã Ninh Cường|Xã Xuân Trường|Xã Xuân Hồng|Xã Xuân Giang|Xã Xuân Hưng|Xã Giao Minh|Xã Giao Thuỷ|Xã Giao Hưng|Xã Giao Hòa|Xã Giao Bình|Xã Giao Phúc|Xã Giao Ninh|Xã Hải Hậu|Xã Hải Tiến|Xã Hải Thịnh|Xã Hải Anh|Xã Hải Hưng|Xã Hải An|Xã Hải Quang|Xã Hải Xuân|Xã Gia Lâm|Xã Gia Tường|Xã Cúc Phương|Xã Phú Sơn|Xã Nho Quan|Xã Thanh Sơn|Xã Quỳnh Lưu|Xã Phú Long|Xã Gia Viễn|Xã Gia Hưng|Xã Gia Vân|Xã Gia Trấn|Xã Đại Hoàng|Xã Gia Phong|Xã Yên Khánh|Xã Khánh Thiện|Xã Khánh Trung|Xã Khánh Nhạc|Xã Khánh Hội|Xã Phát Diệm|Xã Bình Minh|Xã Kim Sơn|Xã Quang Thiện|Xã Chất Bình|Xã Lai Thành|Xã Định Hoá|Xã Kim Đông|Xã Yên Mô|Xã Yên Từ|Xã Yên Mạc|Xã Đồng Thái
Thanh Hóa	Phường Hàm Rồng|Phường Hạc Thành|Phường Bỉm Sơn|Phường Quang Trung|Phường Đông Tiến|Phường Nguyệt Viên|Phường Đông Sơn|Phường Đông Quang|Phường Nam Sầm Sơn|Phường Quảng Phú|Phường Sầm Sơn|Phường Tĩnh Gia|Phường Ngọc Sơn|Phường Tân Dân|Phường Hải Lĩnh|Phường Đào Duy Từ|Phường Trúc Lâm|Phường Hải Bình|Phường Nghi Sơn|Xã Mường Lát|Xã Tam Chung|Xã Mường Lý|Xã Trung Lý|Xã Quang Chiểu|Xã Pù Nhi|Xã Nhi Sơn|Xã Mường Chanh|Xã Hồi Xuân|Xã Trung Thành|Xã Trung Sơn|Xã Phú Lệ|Xã Phú Xuân|Xã Hiền Kiệt|Xã Nam Xuân|Xã Thiên Phủ|Xã Bá Thước|Xã Điền Quang|Xã Điền Lư|Xã Quý Lương|Xã Pù Luông|Xã Cổ Lũng|Xã Văn Nho|Xã Thiết Ống|Xã Trung Hạ|Xã Tam Thanh|Xã Sơn Thủy|Xã Na Mèo|Xã Quan Sơn|Xã Tam Lư|Xã Sơn Điện|Xã Mường Mìn|Xã Yên Khương|Xã Yên Thắng|Xã Giao An|Xã Văn Phú|Xã Linh Sơn|Xã Đồng Lương|Xã Ngọc Lặc|Xã Thạch Lập|Xã Ngọc Liên|Xã Nguyệt Ấn|Xã Kiên Thọ|Xã Minh Sơn|Xã Cẩm Thủy|Xã Cẩm Thạch|Xã Cẩm Tú|Xã Cẩm Vân|Xã Cẩm Tân|Xã Kim Tân|Xã Vân Du|Xã Thạch Quảng|Xã Thạch Bình|Xã Thành Vinh|Xã Ngọc Trạo|Xã Hà Trung|Xã Hà Long|Xã Hoạt Giang|Xã Lĩnh Toại|Xã Tống Sơn|Xã Vĩnh Lộc|Xã Tây Đô|Xã Biện Thượng|Xã Yên Phú|Xã Quý Lộc|Xã Yên Trường|Xã Yên Ninh|Xã Định Hòa|Xã Định Tân|Xã Yên Định|Xã Thọ Xuân|Xã Thọ Long|Xã Xuân Hòa|Xã Lam Sơn|Xã Sao Vàng|Xã Thọ Lập|Xã Xuân Tín|Xã Xuân Lập|Xã Bát Mọt|Xã Yên Nhân|Xã Vạn Xuân|Xã Lương Sơn|Xã Luận Thành|Xã Thắng Lộc|Xã Thường Xuân|Xã Xuân Chinh|Xã Tân Thành|Xã Triệu Sơn|Xã Thọ Bình|Xã Hợp Tiến|Xã Tân Ninh|Xã Đồng Tiến|Xã Thọ Ngọc|Xã Thọ Phú|Xã An Nông|Xã Thiệu Hóa|Xã Thiệu Tiến|Xã Thiệu Quang|Xã Thiệu Toán|Xã Thiệu Trung|Xã Hoằng Hóa|Xã Hoằng Giang|Xã Hoằng Phú|Xã Hoằng Sơn|Xã Hoằng Lộc|Xã Hoằng Châu|Xã Hoằng Tiến|Xã Hoằng Thanh|Xã Hậu Lộc|Xã Triệu Lộc|Xã Đông Thành|Xã Hoa Lộc|Xã Vạn Lộc|Xã Nga Sơn|Xã Tân Tiến|Xã Nga Thắng|Xã Hồ Vương|Xã Nga An|Xã Ba Đình|Xã Như Xuân|Xã Xuân Bình|Xã Hóa Quỳ|Xã Thanh Phong|Xã Thanh Quân|Xã Thượng Ninh|Xã Như Thanh|Xã Xuân Du|Xã Xuân Thái|Xã Mậu Lâm|Xã Yên Thọ|Xã Thanh Kỳ|Xã Nông Cống|Xã Trung Chính|Xã Thắng Lợi|Xã Thăng Bình|Xã Trường Văn|Xã Tượng Lĩnh|Xã Công Chính|Xã Lưu Vệ|Xã Quảng Yên|Xã Quảng Chính|Xã Quảng Ngọc|Xã Quảng Ninh|Xã Quảng Bình|Xã Tiên Trang|Xã Các Sơn|Xã Trường Lâm
Nghệ An	Phường Thành Vinh|Phường Trường Vinh|Phường Vinh Phú|Phường Vinh Lộc|Phường Cửa Lò|Phường Thái Hòa|Phường Tây Hiếu|Phường Hoàng Mai|Phường Quỳnh Mai|Phường Tân Mai|Phường Vinh Hưng|Xã Quế Phong|Xã Thông Thụ|Xã Tiền Phong|Xã Tri Lễ|Xã Mường Quàng|Xã Quỳ Châu|Xã Châu Tiến|Xã Hùng Chân|Xã Châu Bình|Xã Mường Xén|Xã Mỹ Lý|Xã Bắc Lý|Xã Keng Đu|Xã Huồi Tụ|Xã Mường Lống|Xã Na Loi|Xã Nậm Cắn|Xã Hữu Kiệm|Xã Chiêu Lưu|Xã Mường Típ|Xã Na Ngoi|Xã Tương Dương|Xã Nhôn Mai|Xã Hữu Khuông|Xã Nga My|Xã Lượng Minh|Xã Yên Hòa|Xã Yên Na|Xã Tam Quang|Xã Tam Thái|Xã Nghĩa Đàn|Xã Nghĩa Lâm|Xã Nghĩa Thọ|Xã Nghĩa Hưng|Xã Nghĩa Mai|Xã Đông Hiếu|Xã Nghĩa Lộc|Xã Nghĩa Khánh|Xã Quỳ Hợp|Xã Châu Hồng|Xã Châu Lộc|Xã Tam Hợp|Xã Minh Hợp|Xã Mường Ham|Xã Mường Chọng|Xã Quỳnh Văn|Xã Quỳnh Tam|Xã Quỳnh Sơn|Xã Quỳnh Anh|Xã Quỳnh Lưu|Xã Quỳnh Phú|Xã Quỳnh Thắng|Xã Bình Chuẩn|Xã Mậu Thạch|Xã Cam Phục|Xã Châu Khê|Xã Con Cuông|Xã Môn Sơn|Xã Tân Kỳ|Xã Tân Phú|Xã Giai Xuân|Xã Nghĩa Đồng|Xã Tiên Đồng|Xã Tân An|Xã Nghĩa Hành|Xã Anh Sơn|Xã Thành Bình Thọ|Xã Nhân Hòa|Xã Vĩnh Tường|Xã Anh Sơn Đông|Xã Yên Xuân|Xã Hùng Châu|Xã Đức Châu|Xã Hải Châu|Xã Quảng Châu|Xã Diễn Châu|Xã Minh Châu|Xã An Châu|Xã Tân Châu|Xã Yên Thành|Xã Bình Minh|Xã Quang Đồng|Xã Giai Lạc|Xã Đông Thành|Xã Vân Du|Xã Quan Thành|Xã Hợp Minh|Xã Vân Tụ|Xã Bạch Ngọc|Xã Lương Sơn|Xã Đô Lương|Xã Văn Hiến|Xã Thuần Trung|Xã Bạch Hà|Xã Đại Đồng|Xã Hạnh Lâm|Xã Cát Ngạn|Xã Tam Đồng|Xã Sơn Lâm|Xã Hoa Quân|Xã Xuân Lâm|Xã Kim Bảng|Xã Bích Hào|Xã Nghi Lộc|Xã Hải Lộc|Xã Thần Lĩnh|Xã Văn Kiều|Xã Phúc Lộc|Xã Trung Lộc|Xã Đông Lộc|Xã Nam Đàn|Xã Đại Huệ|Xã Vạn An|Xã Kim Liên|Xã Thiên Nhẫn|Xã Hưng Nguyên|Xã Yên Trung|Xã Hưng Nguyên Nam|Xã Lam Thành
Hà Tĩnh	Phường Thành Sen|Phường Trần Phú|Phường Bắc Hồng Lĩnh|Phường Nam Hồng Lĩnh|Phường Hà Huy Tập|Phường Sông Trí|Phường Hải Ninh|Phường Vũng Áng|Phường Hoành Sơn|Xã Hương Sơn|Xã Sơn Hồng|Xã Sơn Tiến|Xã Sơn Tây|Xã Sơn Giang|Xã Sơn Kim 1|Xã Sơn Kim 2|Xã Tứ Mỹ|Xã Kim Hoa|Xã Đức Thọ|Xã Đức Minh|Xã Đức Quang|Xã Đức Thịnh|Xã Đức Đồng|Xã Vũ Quang|Xã Mai Hoa|Xã Thượng Đức|Xã Nghi Xuân|Xã Đan Hải|Xã Tiên Điền|Xã Cổ Đạm|Xã Can Lộc|Xã Hồng Lộc|Xã Tùng Lộc|Xã Trường Lưu|Xã Gia Hanh|Xã Xuân Lộc|Xã Đồng Lộc|Xã Hương Khê|Xã Hà Linh|Xã Hương Bình|Xã Hương Phố|Xã Hương Xuân|Xã Phúc Trạch|Xã Hương Đô|Xã Thạch Hà|Xã Lộc Hà|Xã Mai Phụ|Xã Đông Kinh|Xã Việt Xuyên|Xã Thạch Khê|Xã Đồng Tiến|Xã Thạch Lạc|Xã Toàn Lưu|Xã Thạch Xuân|Xã Cẩm Xuyên|Xã Thiên Cầm|Xã Yên Hòa|Xã Cẩm Bình|Xã Cẩm Hưng|Xã Cẩm Duệ|Xã Cẩm Trung|Xã Cẩm Lạc|Xã Kỳ Xuân|Xã Kỳ Anh|Xã Kỳ Văn|Xã Kỳ Khang|Xã Kỳ Hoa|Xã Kỳ Lạc|Xã Kỳ Thượng
Quảng Trị	Phường Đồng Thuận|Phường Đồng Sơn|Phường Đồng Hới|Phường Ba Đồn|Phường Bắc Gianh|Phường Đông Hà|Phường Nam Đông Hà|Phường Quảng Trị|Xã Minh Hóa|Xã Dân Hóa|Xã Tân Thành|Xã Kim Điền|Xã Kim Phú|Xã Đồng Lê|Xã Tuyên Sơn|Xã Tuyên Lâm|Xã Tuyên Phú|Xã Tuyên Bình|Xã Tuyên Hóa|Xã Phú Trạch|Xã Trung Thuần|Xã Hòa Trạch|Xã Tân Gianh|Xã Quảng Trạch|Xã Nam Ba Đồn|Xã Nam Gianh|Xã Hoàn Lão|Xã Bắc Trạch|Xã Phong Nha|Xã Bố Trạch|Xã Thượng Trạch|Xã Đông Trạch|Xã Nam Trạch|Xã Trường Sơn|Xã Quảng Ninh|Xã Ninh Châu|Xã Trường Ninh|Xã Lệ Ninh|Xã Lệ Thủy|Xã Cam Hồng|Xã Sen Ngư|Xã Tân Mỹ|Xã Trường Phú|Xã Kim Ngân|Xã Vĩnh Linh|Xã Bến Quan|Xã Vĩnh Hoàng|Xã Vĩnh Thủy|Xã Cửa Tùng|Xã Khe Sanh|Xã Lao Bảo|Xã Hướng Lập|Xã Hướng Phùng|Xã Tân Lập|Xã A Dơi|Xã Lìa|Xã Gio Linh|Xã Cửa Việt|Xã Bến Hải|Xã Cồn Tiên|Xã Hướng Hiệp|Xã Đakrông|Xã Ba Lòng|Xã Tà Rụt|Xã La Lay|Xã Cam Lộ|Xã Hiếu Giang|Xã Triệu Phong|Xã Nam Cửa Việt|Xã Triệu Bình|Xã Triệu Cơ|Xã Ái Tử|Xã Diên Sanh|Xã Vĩnh Định|Xã Hải Lăng|Xã Nam Hải Lăng|Xã Mỹ Thủy|Đặc khu Cồn Cỏ
Huế	Phường Phú Xuân|Phường Kim Long|Phường Vỹ Dạ|Phường Thuận Hóa|Phường Hương An|Phường Thủy Xuân|Phường An Cựu|Phường Phong Điền|Phường Phong Phú|Phường Phong Dinh|Phường Phong Thái|Phường Phong Quảng|Phường Thuận An|Phường Dương Nỗ|Phường Mỹ Thượng|Phường Phú Bài|Phường Thanh Thủy|Phường Hương Thủy|Phường Hương Trà|Phường Hóa Châu|Phường Kim Trà|Xã Quảng Điền|Xã Đan Điền|Xã Phú Hồ|Xã Phú Vang|Xã Phú Vinh|Xã Bình Điền|Xã A Lưới 2|Xã A Lưới 5|Xã A Lưới 1|Xã A Lưới 3|Xã A Lưới 4|Xã Phú Lộc|Xã Vinh Lộc|Xã Hưng Lộc|Xã Chân Mây - Lăng Cô|Xã Lộc An|Xã Khe Tre|Xã Nam Đông|Xã Long Quảng
Đà Nẵng	Phường Hải Vân|Phường Liên Chiểu|Phường Hòa Khánh|Phường Thanh Khê|Phường Hải Châu|Phường Hòa Cường|Phường Cẩm Lệ|Phường Sơn Trà|Phường An Hải|Phường Ngũ Hành Sơn|Phường An Khê|Phường Hòa Xuân|Phường Bàn Thạch|Phường Tam Kỳ|Phường Hương Trà|Phường Quảng Phú|Phường Hội An Tây|Phường Hội An|Phường Hội An Đông|Phường Điện Bàn|Phường Điện Bàn Bắc|Phường An Thắng|Phường Điện Bàn Đông|Xã Bà Nà|Xã Hòa Vang|Xã Hòa Tiến|Xã Chiên Đàn|Xã Tây Hồ|Xã Phú Ninh|Xã Tân Hiệp|Xã Hùng Sơn|Xã Tây Giang|Xã Avương|Xã Đông Giang|Xã Sông Kôn|Xã Sông Vàng|Xã Bến Hiên|Xã Đại Lộc|Xã Thượng Đức|Xã Hà Nha|Xã Vu Gia|Xã Phú Thuận|Xã Điện Bàn Tây|Xã Gò Nổi|Xã Nam Phước|Xã Thu Bồn|Xã Duy Xuyên|Xã Duy Nghĩa|Xã Quế Sơn|Xã Xuân Phú|Xã Nông Sơn|Xã Quế Sơn Trung|Xã Quế Phước|Xã Thạnh Mỹ|Xã La Êê|Xã La Dêê|Xã Nam Giang|Xã Bến Giằng|Xã Đắc Pring|Xã Khâm Đức|Xã Phước Hiệp|Xã Phước Năng|Xã Phước Chánh|Xã Phước Thành|Xã Việt An|Xã Phước Trà|Xã Hiệp Đức|Xã Thăng Bình|Xã Thăng An|Xã Đồng Dương|Xã Thăng Phú|Xã Thăng Trường|Xã Thăng Điền|Xã Tiên Phước|Xã Sơn Cẩm Hà|Xã Lãnh Ngọc|Xã Thạnh Bình|Xã Trà My|Xã Trà Liên|Xã Trà Đốc|Xã Trà Tân|Xã Trà Giáp|Xã Trà Leng|Xã Trà Tập|Xã Nam Trà My|Xã Trà Linh|Xã Trà Vân|Xã Núi Thành|Xã Tam Xuân|Xã Đức Phú|Xã Tam Anh|Xã Tam Hải|Xã Tam Mỹ|Đặc khu Hoàng Sa
Quảng Ngãi	Phường Cẩm Thành|Phường Nghĩa Lộ|Phường Trương Quang Trọng|Phường Đức Phổ|Phường Trà Câu|Phường Sa Huỳnh|Phường Đăk Cấm|Phường Kon Tum|Phường Đăk Bla|Xã An Phú|Xã Bình Sơn|Xã Vạn Tường|Xã Bình Minh|Xã Bình Chương|Xã Đông Sơn|Xã Trà Bồng|Xã Thanh Bồng|Xã Đông Trà Bồng|Xã Cà Đam|Xã Tây Trà|Xã Tây Trà Bồng|Xã Thọ Phong|Xã Trường Giang|Xã Ba Gia|Xã Tịnh Khê|Xã Sơn Tịnh|Xã Tư Nghĩa|Xã Vệ Giang|Xã Trà Giang|Xã Nghĩa Giang|Xã Sơn Hà|Xã Sơn Hạ|Xã Sơn Linh|Xã Sơn Thủy|Xã Sơn Kỳ|Xã Sơn Tây Thượng|Xã Sơn Tây|Xã Sơn Tây Hạ|Xã Sơn Mai|Xã Minh Long|Xã Nghĩa Hành|Xã Phước Giang|Xã Đình Cương|Xã Thiện Tín|Xã Mộ Đức|Xã Long Phụng|Xã Mỏ Cày|Xã Lân Phong|Xã Nguyễn Nghiêm|Xã Khánh Cường|Xã Ba Tơ|Xã Ba Vinh|Xã Ba Động|Xã Ba Dinh|Xã Đặng Thùy Trâm|Xã Ba Tô|Xã Ba Vì|Xã Ba Xa|Xã Ngọk Bay|Xã Ia Chim|Xã Đăk Rơ Wa|Xã Đăk Pék|Xã Đăk Plô|Xã Xốp|Xã Ngọc Linh|Xã Đăk Long|Xã Đăk Môn|Xã Bờ Y|Xã Dục Nông|Xã Sa Loong|Xã Đăk Tô|Xã Đăk Sao|Xã Đăk Tờ Kan|Xã Tu Mơ Rông|Xã Ngọk Tụ|Xã Kon Đào|Xã Măng Ri|Xã Măng Bút|Xã Măng Đen|Xã Kon Plông|Xã Đăk Rve|Xã Đăk Kôi|Xã Kon Braih|Xã Đăk Hà|Xã Đăk Pxi|Xã Đăk Ui|Xã Đăk Mar|Xã Ngọk Réo|Xã Sa Thầy|Xã Rờ Kơi|Xã Sa Bình|Xã Ia Đal|Xã Mô Rai|Xã Ia Tơi|Xã Ya Ly|Đặc khu Lý Sơn
Gia Lai	Phường Quy Nhơn Bắc|Phường Quy Nhơn|Phường Quy Nhơn Tây|Phường Quy Nhơn Nam|Phường Quy Nhơn Đông|Phường Tam Quan|Phường Bồng Sơn|Phường Hoài Nhơn Bắc|Phường Hoài Nhơn Tây|Phường Hoài Nhơn|Phường Hoài Nhơn Đông|Phường Hoài Nhơn Nam|Phường Bình Định|Phường An Nhơn|Phường An Nhơn Bắc|Phường An Nhơn Đông|Phường An Nhơn Nam|Phường Diên Hồng|Phường Pleiku|Phường Thống Nhất|Phường Hội Phú|Phường An Phú|Phường An Bình|Phường An Khê|Phường Ayun Pa|Xã Nhơn Châu|Xã An Lão|Xã An Vinh|Xã An Toàn|Xã An Hòa|Xã Hoài Ân|Xã Ân Hảo|Xã Vạn Đức|Xã Ân Tường|Xã Kim Sơn|Xã Phù Mỹ|Xã Bình Dương|Xã Phù Mỹ Bắc|Xã Phù Mỹ Đông|Xã Phù Mỹ Tây|Xã An Lương|Xã Phù Mỹ Nam|Xã Vĩnh Thạnh|Xã Vĩnh Sơn|Xã Vĩnh Thịnh|Xã Vĩnh Quang|Xã Tây Sơn|Xã Bình Hiệp|Xã Bình Khê|Xã Bình An|Xã Bình Phú|Xã Phù Cát|Xã Đề Gi|Xã Hội Sơn|Xã Hòa Hội|Xã Cát Tiến|Xã Xuân An|Xã Ngô Mây|Xã An Nhơn Tây|Xã Tuy Phước|Xã Tuy Phước Bắc|Xã Tuy Phước Đông|Xã Tuy Phước Tây|Xã Vân Canh|Xã Canh Liên|Xã Canh Vinh|Xã Biển Hồ|Xã Gào|Xã Cửu An|Xã Kbang|Xã Đak Rong|Xã Sơn Lang|Xã Krong|Xã Tơ Tung|Xã Kông Bơ La|Xã Đak Đoa|Xã Đak Sơmei|Xã Kon Gang|Xã Ia Băng|Xã KDang|Xã Chư Păh|Xã Ia Khươl|Xã Ia Ly|Xã Ia Phí|Xã Ia Grai|Xã Ia Hrung|Xã Ia Krái|Xã Ia O|Xã Ia Chia|Xã Mang Yang|Xã Ayun|Xã Hra|Xã Lơ Pang|Xã Kon Chiêng|Xã Kông Chro|Xã Chư Krey|Xã Ya Ma|Xã SRó|Xã Đăk Song|Xã Chơ Long|Xã Đức Cơ|Xã Ia Krêl|Xã Ia Dơk|Xã Ia Dom|Xã Ia Pnôn|Xã Ia Nan|Xã Chư Prông|Xã Bàu Cạn|Xã Ia Tôr|Xã Ia Boòng|Xã Ia Púch|Xã Ia Pia|Xã Ia Lâu|Xã Ia Mơ|Xã Chư Sê|Xã Chư Pưh|Xã Bờ Ngoong|Xã Al Bá|Xã Ia Hrú|Xã Ia Ko|Xã Ia Le|Xã Đak Pơ|Xã Ya Hội|Xã Pờ Tó|Xã Ia Pa|Xã Ia Tul|Xã Phú Thiện|Xã Chư A Thai|Xã Ia Hiao|Xã Ia Rbol|Xã Ia Sao|Xã Phú Túc|Xã Ia Dreh|Xã Uar|Xã Ia Rsai
Khánh Hòa	Phường Bắc Nha Trang|Phường Nha Trang|Phường Tây Nha Trang|Phường Nam Nha Trang|Phường Bắc Cam Ranh|Phường Cam Ranh|Phường Ba Ngòi|Phường Cam Linh|Phường Ninh Hòa|Phường Đông Ninh Hòa|Phường Hòa Thắng|Phường Đô Vinh|Phường Bảo An|Phường Phan Rang|Phường Đông Hải|Phường Ninh Chử|Xã Cam Hiệp|Xã Cam Lâm|Xã Cam An|Xã Nam Cam Ranh|Xã Vạn Ninh|Xã Tu Bông|Xã Đại Lãnh|Xã Vạn Thắng|Xã Vạn Hưng|Xã Bắc Ninh Hòa|Xã Tây Ninh Hòa|Xã Hòa Trí|Xã Tân Định|Xã Nam Ninh Hòa|Xã Khánh Vĩnh|Xã Trung Khánh Vĩnh|Xã Bắc Khánh Vĩnh|Xã Tây Khánh Vĩnh|Xã Nam Khánh Vĩnh|Xã Diên Khánh|Xã Diên Điền|Xã Diên Lâm|Xã Diên Thọ|Xã Diên Lạc|Xã Suối Hiệp|Xã Suối Dầu|Xã Khánh Sơn|Xã Tây Khánh Sơn|Xã Đông Khánh Sơn|Xã Bác Ái Tây|Xã Bác Ái|Xã Bác Ái Đông|Xã Ninh Sơn|Xã Lâm Sơn|Xã Mỹ Sơn|Xã Anh Dũng|Xã Công Hải|Xã Vĩnh Hải|Xã Thuận Bắc|Xã Ninh Hải|Xã Xuân Hải|Xã Ninh Phước|Xã Phước Hậu|Xã Phước Dinh|Xã Phước Hữu|Xã Thuận Nam|Xã Phước Hà|Xã Cà Ná|Đặc khu Trường Sa
Đắk Lắk	Phường Tuy Hòa|Phường Bình Kiến|Phường Sông Cầu|Phường Xuân Đài|Phường Phú Yên|Phường Đông Hòa|Phường Hòa Hiệp|Phường Tân Lập|Phường Buôn Ma Thuột|Phường Thành Nhất|Phường Tân An|Phường Ea Kao|Phường Buôn Hồ|Phường Cư Bao|Xã Xuân Lộc|Xã Xuân Cảnh|Xã Xuân Thọ|Xã Đồng Xuân|Xã Xuân Lãnh|Xã Phú Mỡ|Xã Xuân Phước|Xã Tuy An Bắc|Xã Tuy An Đông|Xã Tuy An Tây|Xã Ô Loan|Xã Tuy An Nam|Xã Sơn Hòa|Xã Tây Sơn|Xã Vân Hòa|Xã Suối Trai|Xã Sông Hinh|Xã Đức Bình|Xã Ea Bá|Xã Ea Ly|Xã Sơn Thành|Xã Tây Hòa|Xã Hòa Thịnh|Xã Hòa Mỹ|Xã Hòa Xuân|Xã Phú Hòa 2|Xã Phú Hòa 1|Xã Hòa Phú|Xã Ea Drăng|Xã Ea H'Leo|Xã Ea Hiao|Xã Ea Wy|Xã Ea Khăl|Xã Ea Súp|Xã Ia Lốp|Xã Ea Rốk|Xã Ia Rvê|Xã Ea Bung|Xã Buôn Đôn|Xã Ea Wer|Xã Ea Nuôl|Xã Quảng Phú|Xã Ea Kiết|Xã Ea Tul|Xã Cư M'gar|Xã Ea M'Droh|Xã Cuôr Đăng|Xã Krông Búk|Xã Cư Pơng|Xã Pơng Drang|Xã Ea Drông|Xã Krông Năng|Xã Dliê Ya|Xã Tam Giang|Xã Phú Xuân|Xã Ea Kar|Xã Ea Knốp|Xã Ea Păl|Xã Ea Ô|Xã Cư Yang|Xã M'Drắk|Xã Cư Prao|Xã Ea Riêng|Xã Cư M'ta|Xã Krông Á|Xã Ea Trang|Xã Krông Bông|Xã Dang Kang|Xã Hòa Sơn|Xã Cư Pui|Xã Yang Mao|Xã Krông Pắc|Phường Xa Ea Kly|Xã Ea Phê|Xã Ea Knuếc|Xã Tân Tiến|Xã Vụ Bổn|Xã Krông Ana|Xã Ea Ning|Xã Ea Ktur|Xã Ea Na|Xã Dray Bhăng|Xã Dur Kmăl|Xã Liên Sơn Lắk|Xã Đắk Liêng|Xã Đắk Phơi|Xã Krông Nô|Xã Nam Ka
Lâm Đồng	Phường Mũi Né|Phường Phú Thuỷ|Phường Hàm Thắng|Phường Phan Thiết|Phường Tiến Thành|Phường Bình Thuận|Phường Phước Hội|Phường La Gi|Phường Bắc Gia Nghĩa|Phường Nam Gia Nghĩa|Phường Đông Gia Nghĩa|Phường Lâm Viên - Đà Lạt|Phường Xuân Hương - Đà Lạt|Phường Cam Ly - Đà Lạt|Phường Xuân Trường - Đà Lạt|Phường 2 Bảo Lộc|Phường 1 Bảo Lộc|Phường B’Lao|Phường 3 Bảo Lộc|Phường Lang Biang - Đà Lạt|Xã Tuyên Quang|Xã Liên Hương|Xã Phan Rí Cửa|Xã Tuy Phong|Xã Vĩnh Hảo|Xã Bắc Bình|Xã Phan Sơn|Xã Hải Ninh|Xã Sông Lũy|Xã Lương Sơn|Xã Hồng Thái|Xã Hòa Thắng|Xã Hàm Thuận|Xã La Dạ|Xã Đông Giang|Xã Hồng Sơn|Xã Hàm Thuận Bắc|Xã Hàm Liêm|Xã Hàm Thuận Nam|Xã Hàm Thạnh|Xã Hàm Kiệm|Xã Tân Lập|Xã Tân Thành|Xã Tánh Linh|Xã Bắc Ruộng|Xã Nghị Đức|Xã Đồng Kho|Xã Suối Kiết|Xã Đức Linh|Xã Hoài Đức|Xã Nam Thành|Xã Trà Tân|Xã Tân Minh|Xã Hàm Tân|Xã Tân Hải|Xã Sơn Mỹ|Xã Quảng Sơn|Xã Quảng Hòa|Xã Quảng Khê|Xã Tà Đùng|Xã Cư Jút|Xã Đắk Wil|Xã Nam Dong|Xã Đức Lập|Xã Đắk Mil|Xã Đắk Sắk|Xã Thuận An|Xã Krông Nô|Xã Nam Đà|Xã Nâm Nung|Xã Quảng Phú|Xã Đức An|Xã Đắk Song|Xã Thuận Hạnh|Xã Trường Xuân|Xã Kiến Đức|Xã Quảng Trực|Xã Tuy Đức|Xã Quảng Tân|Xã Nhân Cơ|Xã Quảng Tín|Xã Lạc Dương|Xã Đam Rông 4|Xã Nam Ban Lâm Hà|Xã Đinh Văn Lâm Hà|Xã Đam Rông 3|Xã Đam Rông 2|Xã Nam Hà Lâm Hà|Xã Đam Rông 1|Xã Phú Sơn Lâm Hà|Xã Phúc Thọ Lâm Hà|Xã Tân Hà Lâm Hà|Xã Đơn Dương|Xã D’Ran|Xã Ka Đô|Xã Quảng Lập|Xã Đức Trọng|Xã Hiệp Thạnh|Xã Tân Hội|Xã Ninh Gia|Xã Tà Năng|Xã Tà Hine|Xã Di Linh|Xã Đinh Trang Thượng|Xã Gia Hiệp|Xã Bảo Thuận|Xã Hòa Ninh|Xã Hòa Bắc|Xã Sơn Điền|Xã Bảo Lâm 1|Xã Bảo Lâm 5|Xã Bảo Lâm 4|Xã Bảo Lâm 2|Xã Bảo Lâm 3|Xã Đạ Huoai|Xã Đạ Huoai 2|Xã Đạ Huoai 3|Xã Đạ Tẻh|Xã Đạ Tẻh 3|Xã Đạ Tẻh 2|Xã Cát Tiên|Xã Cát Tiên 3|Xã Cát Tiên 2|Đặc khu Phú Quý
Đồng Nai	Phường Bình Phước|Phường Đồng Xoài|Phường Phước Long|Phường Phước Bình|Phường Bình Long|Phường An Lộc|Phường Chơn Thành|Phường Minh Hưng|Phường Trảng Dài|Phường Hố Nai|Phường Tam Hiệp|Phường Long Bình|Phường Trấn Biên|Phường Biên Hòa|Phường Long Khánh|Phường Bình Lộc|Phường Bảo Vinh|Phường Xuân Lập|Phường Hàng Gòn|Phường Tân Triều|Phường Tam Phước|Phường Phước Tân|Phường Long Hưng|Xã Bù Gia Mập|Xã Đăk Ơ|Xã Đa Kia|Xã Bình Tân|Xã Phú Riềng|Xã Long Hà|Xã Phú Trung|Xã Phú Nghĩa|Phường Lộc Ninh|Xã Lộc Tấn|Xã Lộc Thạnh|Xã Lộc Quang|Xã Lộc Thành|Xã Lộc Hưng|Xã Thiện Hưng|Xã Hưng Phước|Xã Tân Tiến|Xã Tân Hưng|Xã Minh Đức|Xã Tân Quan|Phường Tân Khai|Phường Đồng Phú|Xã Tân Lợi|Xã Thuận Lợi|Xã Đồng Tâm|Xã Bù Đăng|Xã Đak Nhau|Xã Thọ Sơn|Xã Bom Bo|Xã Nghĩa Trung|Xã Phước Sơn|Xã Nha Bích|Phường Tân Phú|Xã Đak Lua|Xã Nam Cát Tiên|Xã Tà Lài|Xã Phú Lâm|Phường Trị An|Xã Phú Lý|Xã Tân An|Xã Định Quán|Xã Thanh Sơn|Xã Phú Vinh|Xã Phú Hòa|Xã La Ngà|Phường Trảng Bom|Xã Bàu Hàm|Xã Bình Minh|Xã Hưng Thịnh|Xã An Viễn|Xã Thống Nhất|Xã Gia Kiệm|Phường Dầu Giây|Xã Xuân Quế|Xã Cẩm Mỹ|Xã Xuân Đường|Xã Xuân Đông|Xã Sông Ray|Phường Long Thành|Xã An Phước|Xã Bình An|Xã Long Phước|Xã Phước Thái|Phường Xuân Lộc|Xã Xuân Bắc|Xã Xuân Thành|Xã Xuân Hòa|Xã Xuân Phú|Xã Xuân Định|Phường Nhơn Trạch|Xã Đại Phước|Xã Phước An
Hồ Chí Minh	Phường Thủ Dầu Một|Phường Phú Lợi|Phường Bình Dương|Phường Phú An|Phường Chánh Hiệp|Phường Bến Cát|Phường Chánh Phú Hòa|Phường Long Nguyên|Phường Tây Nam|Phường Thới Hòa|Phường Hòa Lợi|Phường Tân Uyên|Phường Tân Khánh|Phường Vĩnh Tân|Phường Bình Cơ|Phường Tân Hiệp|Phường Dĩ An|Phường Tân Đông Hiệp|Phường Đông Hòa|Phường Lái Thiêu|Phường Thuận Giao|Phường An Phú|Phường Thuận An|Phường Bình Hòa|Phường Vũng Tàu|Phường Tam Thắng|Phường Rạch Dừa|Phường Phước Thắng|Phường Bà Rịa|Phường Long Hương|Phường Tam Long|Phường Phú Mỹ|Phường Tân Hải|Phường Tân Phước|Phường Tân Thành|Phường Tân Định|Phường Sài Gòn|Phường Bến Thành|Phường Cầu Ông Lãnh|Phường An Phú Đông|Phường Thới An|Phường Tân Thới Hiệp|Phường Trung Mỹ Tây|Phường Đông Hưng Thuận|Phường Linh Xuân|Phường Tam Bình|Phường Hiệp Bình|Phường Thủ Đức|Phường Long Bình|Phường Tăng Nhơn Phú|Phường Phước Long|Phường Long Phước|Phường Long Trường|Phường An Nhơn|Phường An Hội Đông|Phường An Hội Tây|Phường Gò Vấp|Phường Hạnh Thông|Phường Thông Tây Hội|Phường Bình Lợi Trung|Phường Bình Quới|Phường Bình Thạnh|Phường Gia Định|Phường Thạnh Mỹ Tây|Phường Tân Sơn Nhất|Phường Tân Sơn Hòa|Phường Bảy Hiền|Phường Tân Hòa|Phường Tân Bình|Phường Tân Sơn|Phường Tây Thạnh|Phường Tân Sơn Nhì|Phường Phú Thọ Hòa|Phường Phú Thạnh|Phường Tân Phú|Phường Đức Nhuận|Phường Cầu Kiệu|Phường Phú Nhuận|Phường An Khánh|Phường Bình Trưng|Phường Cát Lái|Phường Xuân Hòa|Phường Nhiêu Lộc|Phường Bàn Cờ|Phường Hòa Hưng|Phường Diên Hồng|Phường Vườn Lài|Phường Hòa Bình|Phường Phú Thọ|Phường Bình Thới|Phường Minh Phụng|Phường Xóm Chiếu|Phường Khánh Hội|Phường Vĩnh Hội|Phường Chợ Quán|Phường An Đông|Phường Chợ Lớn|Phường Phú Lâm|Phường Bình Phú|Phường Bình Tây|Phường Bình Tiên|Phường Chánh Hưng|Phường Bình Đông|Phường Phú Định|Phường Bình Hưng Hòa|Phường Bình Tân|Phường Bình Trị Đông|Phường Tân Tạo|Phường An Lạc|Phường Tân Hưng|Phường Tân Thuận|Phường Phú Thuận|Phường Tân Mỹ|Xã Dầu Tiếng|Xã Minh Thạnh|Xã Long Hòa|Xã Thanh An|Xã Trừ Văn Thố|Xã Bàu Bàng|Xã Phú Giáo|Xã Phước Thành|Xã An Long|Xã Phước Hòa|Xã Bắc Tân Uyên|Xã Thường Tân|Xã Long Sơn|Xã Ngãi Giao|Xã Xuân Sơn|Xã Bình Giã|Xã Châu Đức|Xã Kim Long|Xã Nghĩa Thành|Xã Hồ Tràm|Xã Xuyên Mộc|Xã Bàu Lâm|Xã Hòa Hội|Xã Hòa Hiệp|Xã Bình Châu|Xã Long Điền|Xã Long Hải|Xã Đất Đỏ|Xã Phước Hải|Xã Châu Pha|Xã Tân An Hội|Xã An Nhơn Tây|Xã Nhuận Đức|Xã Thái Mỹ|Xã Phú Hòa Đông|Xã Bình Mỹ|Xã Củ Chi|Xã Hóc Môn|Xã Đông Thạnh|Xã Xuân Thới Sơn|Xã Bà Điểm|Xã Tân Nhựt|Xã Vĩnh Lộc|Xã Tân Vĩnh Lộc|Xã Bình Lợi|Xã Bình Hưng|Xã Hưng Long|Xã Bình Chánh|Xã Nhà Bè|Xã Hiệp Phước|Xã Cần Giờ|Xã Bình Khánh|Xã An Thới Đông|Xã Thạnh An|Đặc khu Côn Đảo
Tây Ninh	Phường Tân Ninh|Phường Bình Minh|Phường Ninh Thạnh|Phường Long Hoa|Phường Thanh Điền|Phường Hòa Thành|Phường Gò Dầu|Phường Gia Lộc|Phường Trảng Bàng|Phường An Tịnh|Phường Long An|Phường Tân An|Phường Khánh Hậu|Phường Kiến Tường|Xã Tân Biên|Xã Tân Lập|Xã Thạnh Bình|Xã Trà Vong|Xã Tân Châu|Xã Tân Đông|Xã Tân Hội|Xã Tân Hòa|Xã Tân Thành|Xã Tân Phú|Xã Dương Minh Châu|Xã Cầu Khởi|Xã Lộc Ninh|Xã Châu Thành|Xã Hảo Đước|Xã Phước Vinh|Xã Hòa Hội|Xã Ninh Điền|Xã Thạnh Đức|Xã Phước Thạnh|Xã Truông Mít|Xã Bến Cầu|Xã Long Chữ|Xã Long Thuận|Xã Hưng Thuận|Xã Phước Chỉ|Xã Tân Hưng|Xã Hưng Điền|Xã Vĩnh Thạnh|Xã Vĩnh Châu|Xã Vĩnh Hưng|Xã Khánh Hưng|Xã Tuyên Bình|Xã Bình Hiệp|Xã Bình Hòa|Xã Tuyên Thạnh|Xã Mộc Hoá|Xã Tân Thạnh|Xã Nhơn Hòa Lập|Xã Hậu Thạnh|Xã Nhơn Ninh|Xã Thạnh Hóa|Xã Bình Thành|Xã Thạnh Phước|Xã Tân Tây|Xã Đông Thành|Xã Mỹ Quý|Xã Đức Huệ|Xã Hậu Nghĩa|Xã Đức Hòa|Xã An Ninh|Xã Hiệp Hòa|Xã Đức Lập|Xã Mỹ Hạnh|Xã Hòa Khánh|Xã Bến Lức|Xã Thạnh Lợi|Xã Lương Hòa|Xã Bình Đức|Xã Mỹ Yên|Xã Thủ Thừa|Xã Mỹ Thạnh|Xã Mỹ An|Xã Tân Long|Xã Tân Trụ|Xã Nhựt Tảo|Xã Vàm Cỏ|Xã Cần Đước|Xã Rạch Kiến|Xã Long Cang|Xã Mỹ Lệ|Xã Tân Lân|Xã Long Hựu|Xã Cần Giuộc|Xã Phước Lý|Xã Mỹ Lộc|Xã Phước Vĩnh Tây|Xã Tân Tập|Xã Tầm Vu|Xã Vĩnh Công|Xã Thuận Mỹ|Xã An Lục Long
Đồng Tháp	Phường Đạo Thạnh|Phường Mỹ Tho|Phường Thới Sơn|Phường Mỹ Phong|Phường Trung An|Phường Long Thuận|Phường Gò Công|Phường Bình Xuân|Phường Mỹ Phước Tây|Phường Thanh Hòa|Phường Cai Lậy|Phường Nhị Quý|Phường Sơn Qui|Phường Cao Lãnh|Phường Mỹ Ngãi|Phường Mỹ Trà|Phường Sa Đéc|Phường An Bình|Phường Hồng Ngự|Phường Thường Lạc|Xã Tân Phước 1|Xã Tân Phước 2|Xã Hưng Thạnh|Xã Tân Phước 3|Xã Cái Bè|Xã Hậu Mỹ|Xã Mỹ Thiện|Xã Hội Cư|Xã Mỹ Đức Tây|Xã Mỹ Lợi|Xã Thanh Hưng|Xã An Hữu|Xã Thạnh Phú|Xã Mỹ Thành|Xã Tân Phú|Xã Bình Phú|Xã Hiệp Đức|Xã Long Tiên|Xã Ngũ Hiệp|Xã Châu Thành|Xã Tân Hương|Xã Long Hưng|Xã Long Định|Xã Bình Trưng|Xã Vĩnh Kim|Xã Kim Sơn|Xã Chợ Gạo|Xã Mỹ Tịnh An|Xã Lương Hòa Lạc|Xã Tân Thuận Bình|Xã An Thạnh Thủy|Xã Bình Ninh|Xã Vĩnh Bình|Xã Đồng Sơn|Xã Phú Thành|Xã Vĩnh Hựu|Xã Long Bình|Xã Tân Thới|Xã Tân Phú Đông|Xã Tân Hòa|Xã Gia Thuận|Xã Tân Đông|Xã Tân Điền|Xã Gò Công Đông|Xã Tân Hồng|Xã Tân Hộ Cơ|Xã Tân Thành|Xã An Phước|Xã Thường Phước|Xã Long Khánh|Xã Long Phú Thuận|Xã Tràm Chim|Xã Tam Nông|Xã An Hòa|Xã Phú Cường|Xã An Long|Xã Phú Thọ|Xã Tháp Mười|Xã Phương Thịnh|Xã Trường Xuân|Xã Mỹ Quí|Xã Đốc Binh Kiều|Xã Thanh Mỹ|Xã Mỹ Thọ|Xã Ba Sao|Xã Phong Mỹ|Xã Mỹ Hiệp|Xã Bình Hàng Trung|Xã Thanh Bình|Xã Tân Long|Xã Tân Thạnh|Xã Bình Thành|Xã Lấp Vò|Xã Mỹ An Hưng|Xã Tân Khánh Trung|Xã Hòa Long|Xã Tân Dương|Xã Lai Vung|Xã Phong Hòa|Xã Phú Hựu|Xã Tân Nhuận Đông|Xã Tân Phú Trung
Vĩnh Long	Phường Phú Khương|Phường An Hội|Phường Sơn Đông|Phường Bến Tre|Phường Phú Tân|Phường Trà Vinh|Phường Nguyệt Hóa|Phường Long Đức|Phường Hòa Thuận|Phường Duyên Hải|Phường Trường Long Hòa|Phường Long Châu|Phường Phước Hậu|Phường Tân Ngãi|Phường Thanh Đức|Phường Tân Hạnh|Phường Cái Vồn|Phường Bình Minh|Phường Đông Thành|Xã Giao Long|Xã Phú Túc|Xã Tân Phú|Xã Tiên Thủy|Xã Chợ Lách|Xã Phú Phụng|Xã Vĩnh Thành|Xã Hưng Khánh Trung|Xã Mỏ Cày|Xã Phước Mỹ Trung|Xã Tân Thành Bình|Xã Đồng Khởi|Xã Nhuận Phú Tân|Xã An Định|Xã Thành Thới|Xã Hương Mỹ|Xã Giồng Trôm|Xã Lương Hòa|Xã Lương Phú|Xã Châu Hòa|Xã Phước Long|Xã Tân Hào|Xã Hưng Nhượng|Xã Bình Đại|Xã Phú Thuận|Xã Lộc Thuận|Xã Châu Hưng|Xã Thạnh Trị|Xã Thạnh Phước|Xã Thới Thuận|Xã Ba Tri|Xã Mỹ Chánh Hòa|Xã Bảo Thạnh|Xã Tân Xuân|Xã An Ngãi Trung|Xã An Hiệp|Xã Tân Thủy|Xã Thạnh Phú|Xã Quới Điền|Xã Đại Điền|Xã Thạnh Hải|Xã An Qui|Xã Thạnh Phong|Xã Càng Long|Xã An Trường|Xã Tân An|Xã Bình Phú|Xã Nhị Long|Xã Cầu Kè|Xã An Phú Tân|Xã Phong Thạnh|Xã Tam Ngãi|Xã Tiểu Cần|Xã Hùng Hòa|Xã Tập Ngãi|Xã Tân Hòa|Xã Châu Thành|Xã Song Lộc|Xã Hưng Mỹ|Xã Hòa Minh|Xã Long Hòa|Xã Cầu Ngang|Xã Mỹ Long|Xã Vinh Kim|Xã Nhị Trường|Xã Hiệp Mỹ|Xã Trà Cú|Xã Tập Sơn|Xã Lưu Nghiệp Anh|Xã Hàm Giang|Xã Đại An|Xã Đôn Châu|Xã Long Hiệp|Xã Long Thành|Xã Long Hữu|Xã Ngũ Lạc|Xã Long Vĩnh|Xã Đông Hải|Xã An Bình|Xã Long Hồ|Xã Phú Quới|Xã Nhơn Phú|Xã Bình Phước|Xã Cái Nhum|Xã Tân Long Hội|Xã Trung Thành|Xã Quới An|Xã Quới Thiện|Xã Trung Hiệp|Xã Trung Ngãi|Xã Hiếu Phụng|Xã Hiếu Thành|Xã Tam Bình|Xã Cái Ngang|Xã Hòa Hiệp|Xã Song Phú|Xã Ngãi Tứ|Xã Tân Lược|Xã Mỹ Thuận|Xã Tân Quới|Xã Trà Ôn|Xã Hòa Bình|Xã Trà Côn|Xã Vĩnh Xuân|Xã Lục Sĩ Thành
An Giang	Phường Bình Đức|Phường Mỹ Thới|Phường Long Xuyên|Phường Châu Đốc|Phường Vĩnh Tế|Phường Tân Châu|Phường Long Phú|Phường Thới Sơn|Phường Chi Lăng|Phường Tịnh Biên|Phường Rạch Giá|Phường Vĩnh Thông|Phường Tô Châu|Phường Hà Tiên|Xã Mỹ Hòa Hưng|Xã An Phú|Xã Khánh Bình|Xã Nhơn Hội|Xã Phú Hữu|Xã Vĩnh Hậu|Xã Vĩnh Xương|Xã Tân An|Xã Châu Phong|Xã Phú Tân|Xã Chợ Vàm|Xã Phú Lâm|Xã Hòa Lạc|Xã Phú An|Xã Bình Thạnh Đông|Xã Châu Phú|Xã Mỹ Đức|Xã Vĩnh Thạnh Trung|Xã Thạnh Mỹ Tây|Xã Bình Mỹ|Xã An Cư|Xã Núi Cấm|Xã Tri Tôn|Xã Ba Chúc|Xã Vĩnh Gia|Xã Ô Lâm|Xã Cô Tô|Xã An Châu|Xã Cần Đăng|Xã Vĩnh An|Xã Bình Hòa|Xã Vĩnh Hanh|Xã Chợ Mới|Xã Long Điền|Xã Cù Lao Giêng|Xã Nhơn Mỹ|Xã Long Kiến|Xã Hội An|Xã Thoại Sơn|Xã Phú Hòa|Xã Óc Eo|Xã Tây Phú|Xã Vĩnh Trạch|Xã Định Mỹ|Xã Tiên Hải|Xã Kiên Lương|Xã Hòa Điền|Xã Vĩnh Điều|Xã Giang Thành|Xã Sơn Hải|Xã Hòn Nghệ|Xã Hòn Đất|Xã Bình Sơn|Xã Bình Giang|Xã Sơn Kiên|Xã Mỹ Thuận|Xã Tân Hiệp|Xã Tân Hội|Xã Thạnh Đông|Xã Châu Thành|Xã Thạnh Lộc|Xã Bình An|Xã Giồng Riềng|Xã Thạnh Hưng|Xã Ngọc Chúc|Xã Hòa Hưng|Xã Long Thạnh|Xã Hòa Thuận|Xã Gò Quao|Xã Định Hòa|Xã Vĩnh Hòa Hưng|Xã Vĩnh Tuy|Xã An Biên|Xã Tây Yên|Xã Đông Thái|Xã Vĩnh Hòa|Xã An Minh|Xã Đông Hòa|Xã U Minh Thượng|Xã Tân Thạnh|Xã Đông Hưng|Xã Vân Khánh|Xã Vĩnh Phong|Xã Vĩnh Bình|Xã Vĩnh Thuận|Đặc khu Phú Quốc|Đặc khu Thổ Châu|Đặc khu Kiên Hải
Cần Thơ	Phường Cái Khế|Phường Ninh Kiều|Phường Tân An|Phường An Bình|Phường Ô Môn|Phường Thới Long|Phường Phước Thới|Phường Bình Thủy|Phường Thới An Đông|Phường Long Tuyền|Phường Cái Răng|Phường Hưng Phú|Phường Thốt Nốt|Phường Tân Lộc|Phường Trung Nhứt|Phường Thuận Hưng|Phường Vị Thanh|Phường Vị Tân|Phường Ngã Bảy|Phường Đại Thành|Phường Long Mỹ|Phường Long Bình|Phường Long Phú 1|Phường Sóc Trăng|Phường Phú Lợi|Phường Mỹ Xuyên|Phường Ngã Năm|Phường Mỹ Quới|Phường Vĩnh Châu|Phường Khánh Hòa|Phường Vĩnh Phước|Xã Thạnh An|Xã Vĩnh Thạnh|Xã Vĩnh Trinh|Xã Thạnh Quới|Xã Thạnh Phú|Xã Trung Hưng|Xã Thới Lai|Xã Cờ Đỏ|Xã Thới Hưng|Xã Đông Hiệp|Xã Đông Thuận|Xã Trường Thành|Xã Trường Xuân|Xã Phong Điền|Xã Trường Long|Xã Nhơn Ái|Xã Hỏa Lựu|Xã Tân Hòa|Xã Trường Long Tây|Xã Thạnh Xuân|Xã Châu Thành|Xã Đông Phước|Xã Phú Hữu|Xã Hòa An|Xã Hiệp Hưng|Xã Tân Bình|Xã Thạnh Hòa|Xã Phụng Hiệp|Xã Phương Bình|Xã Tân Phước Hưng|Xã Vị Thủy|Xã Vĩnh Thuận Đông|Xã Vĩnh Tường|Xã Vị Thanh 1|Xã Vĩnh Viễn|Xã Lương Tâm|Xã Xà Phiên|Xã Kế Sách|Xã An Lạc Thôn|Xã Phong Nẫm|Xã Thới An Hội|Xã Nhơn Mỹ|Xã Đại Hải|Xã Mỹ Tú|Xã Phú Tâm|Xã Hồ Đắc Kiện|Xã Long Hưng|Xã Thuận Hòa|Xã Mỹ Hương|Xã An Ninh|Xã Mỹ Phước|Xã An Thạnh|Xã Cù Lao Dung|Xã Long Phú|Xã Đại Ngãi|Xã Trường Khánh|Xã Tân Thạnh|Xã Trần Đề|Xã Liêu Tú|Xã Lịch Hội Thượng|Xã Tài Văn|Xã Thạnh Thới An|Xã Nhu Gia|Xã Hòa Tú|Xã Ngọc Tố|Xã Gia Hòa|Xã Tân Long|Xã Phú Lộc|Xã Lâm Tân|Xã Vĩnh Lợi|Xã Vĩnh Hải|Xã Lai Hòa
Cà Mau	Phường Bạc Liêu|Phường Vĩnh Trạch|Phường Hiệp Thành|Phường Giá Rai|Phường Láng Tròn|Phường An Xuyên|Phường Lý Văn Lâm|Phường Tân Thành|Phường Hòa Thành|Xã Hồng Dân|Xã Ninh Quới|Xã Vĩnh Lộc|Xã Ninh Thạnh Lợi|Xã Phước Long|Xã Vĩnh Phước|Xã Vĩnh Thanh|Xã Phong Hiệp|Xã Hòa Bình|Xã Châu Thới|Xã Vĩnh Lợi|Xã Hưng Hội|Xã Vĩnh Mỹ|Xã Vĩnh Hậu|Xã Phong Thạnh|Xã Gành Hào|Xã Đông Hải|Xã Long Điền|Xã An Trạch|Xã Định Thành|Xã Nguyễn Phích|Xã U Minh|Xã Khánh An|Xã Khánh Lâm|Xã Thới Bình|Xã Biển Bạch|Xã Trí Phải|Xã Tân Lộc|Xã Hồ Thị Kỷ|Xã Trần Văn Thời|Xã Sông Đốc|Xã Đá Bạc|Xã Khánh Bình|Xã Khánh Hưng|Xã Cái Nước|Xã Lương Thế Trân|Xã Tân Hưng|Xã Hưng Mỹ|Xã Đầm Dơi|Xã Tạ An Khương|Xã Trần Phán|Xã Tân Thuận|Xã Quách Phẩm|Xã Thanh Tùng|Xã Tân Tiến|Xã Năm Căn|Xã Đất Mới|Xã Tam Giang|Xã Cái Đôi Vàm|Xã Phú Mỹ|Xã Phú Tân|Xã Nguyễn Việt Khái|Xã Tân Ân|Xã Phan Ngọc Hiển|Xã Đất Mũi
    """

    _PROVINCE_ALIASES = {
        "Hồ Chí Minh": [
            "HCM", "HCMc", "HCMC", "Ho Chi Minh",
            "TPHCM", "TP.HCM", "TP. HCM", "TP HCM", "H.CM", "H.C.M",
            "T. HCM", "T HCM", "TPHồ Chí Minh", "TP. Hồ Chí Minh",
            "TP Hồ Chí Minh", "Thành phố Hồ Chí Minh",
        ],
        "Hà Nội": ["HN", "Ha Noi", "TP. Hà Nội", "TP Hà Nội", "Thành phố Hà Nội"],
        "Hải Phòng": ["HP", "Hai Phong", "TP. Hải Phòng", "TP Hải Phòng",
                      "Thành phố Hải Phòng"],
        "Cần Thơ": ["CT", "Can Tho", "TP. Cần Thơ", "TP Cần Thơ",
                    "Thành phố Cần Thơ"],
        "Đà Nẵng": ["DN", "Da Nang", "TP. Đà Nẵng", "TP Đà Nẵng",
                    "Thành phố Đà Nẵng"],
        "Huế": ["Thành phố Huế", "TP. Huế", "TP Huế"],
    }

    # Precompiled regexes for cleaning
    _RE_ZERO_WIDTH = re.compile(r"[\u200b-\u200d\ufeff\u00ad]")
    _RE_SPACES = re.compile(r"[\t\xa0\u2000-\u200a\u202f\u205f\u3000]+")
    _RE_NEWLINES = re.compile(r"\r\n|\r|\n")
    _RE_PAREN = re.compile(r"[\(\[][^\)\]]*[\)\]]")
    _RE_TRAILING_COUNTRY = re.compile(
        r"(?:(?:\s*[,;\-–—]\s*)|\s+)"
        r"(?:\(\s*(?:việt\s*nam|viet\s*nam|vietnam|vn)\s*\)|"
        r"\b(?:việt\s*nam|viet\s*nam|vietnam|vn)\b)\s*$"
        r"|(?:\s*[,;]\s*|\s+-\s*)\b\d{5,6}\b\s*$",
        re.I,
    )
    _RE_TRAILING_LANDMARK = re.compile(
        r"\s*(?:[-–—,;])\s*"
        r"(?:gần|gan|đối\s*diện|doi\s*dien|bên\s*cạnh|ben\s*canh|"
        r"kế\s*bên|ke\s*ben)\b.*$",
        re.I,
    )
    _RE_TRAILING_PHONE = re.compile(
        r"(?:\s*[-–—,;:|]\s*|\s+)"
        r"(?:\b(?:điện\s*thoại|dien\s*thoai|đt|dt|sđt|sdt|dđ|dd|hotline|"
        r"liên\s*hệ|lien\s*he|lh|phone|tel|mobile|zalo)\b\s*[:.\-]?\s*)?"
        r"((?:\(?\s*\+?\s*84\s*\)?|\b0)(?:[.\-\s]?\d){8,10})\b\s*$",
        re.I,
    )
    _RE_TRAILING_PHONE_LABEL = re.compile(
        r"(?:\s*[-–—,;:|]\s*|\s+)"
        r"\b(?:điện\s*thoại|dien\s*thoai|đt|dt|sđt|sdt|dđ|dd|hotline|"
        r"liên\s*hệ|lien\s*he|lh|phone|tel|mobile|zalo)\b\s*[:.\-]?\s*$",
        re.I,
    )
    _RE_LEADING_ADDR_LABEL = re.compile(
        r"^\s*(?:(?:địa\s*chỉ|dia\s*chi|đ/c|d/c|address|addr)\s*[:.\-–—]?\s*"
        r"|(?:đc|dc|add)\s*[:\-–—]\s*)",
        re.I,
    )
    _RE_LEADING_PHONE = re.compile(
        r"^\s*[^,;]{0,60}?"
        r"(?:\b(?:điện\s*thoại|dien\s*thoai|đt|dt|sđt|sdt|dđ|dd|hotline|"
        r"liên\s*hệ|lien\s*he|lh|phone|tel|mobile|zalo)\b\s*[:.\-]?\s*)?"
        r"((?:\(?\s*\+?\s*84\s*\)?|\b0)(?:[.\-\s]?\d){8,10})\b"
        r"\s*(?:[-–—:|]\s*)?(?:[,;]\s*)?(?=\s*[^\s,;.])",
        re.I,
    )
    _RE_LEADING_ZEROS = re.compile(r"0+(\d)")
    _RE_REPEAT_ALPHA = re.compile(r"([a-z])\1+")
    _RE_DATE_NUM = re.compile(r"^(\d{1,2})\s*[/\-]\s*(\d{1,2})(?:\s+|$)(.*)$")
    _RE_DATE_THANG = re.compile(
        r"^(.+?)\s+(?:tháng|thang)\s+(.+)$", re.I
    )
    _RE_ALNUM_NUM = re.compile(r"^\d+[a-zA-Z]?$")
    _RE_TELEX_MID_TONE = re.compile(r"([aeiouy])[sfrxj](?=(?:ch|ng|nh|[cmnpt])$)")
    _RE_ALT_DELIM_DASH = re.compile(r"\s+[-–—]\s+")
    _RE_ALT_DELIM_PIPE = re.compile(r"\s*\|\s*")
    _RE_ALT_DELIM_SLASH = re.compile(r"\s+/\s+")

    # ------------------------------------------------------------ index
    class _FastIndex:
        """Exact dicts + initialism maps + bare-only multi-edit fuzzy index."""

        def __init__(self, names, aliases=(), ambiguous_aliases=(), role=""):
            self.role = role
            seen = set()
            clean = []
            for name in names:
                name = (name or "").strip()
                if name and name not in seen:
                    seen.add(name)
                    clean.append(name)
            self.names = clean
            # entries: (output_name, key, acc, is_alias, bare_key, bare_acc, bare_name)
            self.entries = []
            self.entry_meta = []
            meta_by_name = {}
            key_ids = {}
            num_key_ids = {}
            dedup_key_ids = {}
            list_keys = set()
            bare_key_to_ids = {}

            def add_num_key(k, idx):
                if "0" in k:
                    nk = Solution._num_key(k)
                    if nk and nk != k:
                        num_key_ids.setdefault(nk, set()).add(idx)

            def add_dedup_key(bk, idx):
                if len(bk) >= 5:
                    dk = Solution._dedup_key(bk)
                    if dk and dk != bk:
                        dedup_key_ids.setdefault(dk, set()).add(idx)

            strip_prefixes = (
                Solution._STRIP_PROVINCE if role == "province"
                else Solution._STRIP_WARD if role == "ward"
                else Solution._STRIP_STREET
            )
            key_fn = Solution._key
            acc_fn = Solution._acc
            split_fn = Solution._split_prefix
            entries = self.entries
            entries_append = entries.append
            entry_meta = self.entry_meta
            meta_append = entry_meta.append

            for name in clean:
                key = key_fn(name)
                acc = acc_fn(name)
                _, bare_name = split_fn(name, strip_prefixes)
                if not bare_name or bare_name == name:
                    bare_name = name
                    bare_key = key
                    bare_acc = acc
                else:
                    bare_key = key_fn(bare_name)
                    bare_acc = acc_fn(bare_name)

                idx = len(entries)
                entries_append((name, key, acc, False, bare_key, bare_acc, bare_name))
                meta = (name.strip().casefold(), "".join(name.split()).casefold())
                meta_by_name[name] = meta
                meta_append(meta)
                if key:
                    s = key_ids.get(key)
                    if s is None:
                        key_ids[key] = {idx}
                    else:
                        s.add(idx)
                    list_keys.add(key)
                    add_num_key(key, idx)
                if bare_key:
                    bs = bare_key_to_ids.get(bare_key)
                    if bs is None:
                        bare_key_to_ids[bare_key] = {idx}
                    else:
                        bs.add(idx)
                    add_dedup_key(bare_key, idx)
                    if bare_key != key:
                        add_num_key(bare_key, idx)

            alias_keys = set()
            for target, alias in aliases:
                if target not in seen:
                    continue
                key = key_fn(alias)
                if not key or key in list_keys or key in alias_keys:
                    continue
                _, bare_name = split_fn(target, strip_prefixes)
                if not bare_name or bare_name == target:
                    bare_name = target
                    bare_key = key_fn(target)
                    bare_acc = acc_fn(target)
                else:
                    bare_key = key_fn(bare_name)
                    bare_acc = acc_fn(bare_name)
                idx = len(entries)
                entries_append((target, key, acc_fn(alias), True,
                                bare_key, bare_acc, bare_name))
                meta_append(meta_by_name[target])
                s = key_ids.get(key)
                if s is None:
                    key_ids[key] = {idx}
                else:
                    s.add(idx)
                alias_keys.add(key)
                add_num_key(key, idx)

            self.key_ids = {k: tuple(v) if len(v) == 1 else tuple(sorted(v))
                            for k, v in key_ids.items()}
            self.num_key_ids = {k: tuple(v) if len(v) == 1 else tuple(sorted(v))
                                for k, v in num_key_ids.items()}
            self.dedup_key_ids = {k: tuple(v) if len(v) == 1 else tuple(sorted(v))
                                  for k, v in dedup_key_ids.items()}

            # Ambiguous aliases (e.g. "DN" when both Đà Nẵng and Đồng Nai exist)
            name_to_idx = {}
            for i, e in enumerate(entries):
                if not e[3] and e[0] not in name_to_idx:
                    name_to_idx[e[0]] = i
            amb_map = {}
            for target, alias in ambiguous_aliases:
                if target not in name_to_idx:
                    continue
                k = key_fn(alias)
                if k and k not in self.key_ids:
                    lst = amb_map.setdefault(k, [])
                    ti = name_to_idx[target]
                    if ti not in lst:
                        lst.append(ti)
            self.ambiguous_aliases = amb_map

            # Initialism maps for ALL 3 roles (using bare names)
            initial_map = defaultdict(list)
            reverse_initial = defaultdict(list)
            init_fn = Solution._initialism_of_name
            abbr_fn = Solution._abbreviation_key
            for i, entry in enumerate(entries):
                if entry[3]:
                    continue
                bname = entry[6]
                if " " in bname:
                    ini = init_fn(bname)
                    if ini:
                        initial_map[ini].append(i)
                if len(bname) <= 9 and bname and bname[0].isupper():
                    abbr = abbr_fn(bname)
                    if abbr:
                        reverse_initial[abbr].append(i)
            self.initial_map = dict(initial_map)
            self.reverse_initial = dict(reverse_initial)

            # Bare-only fuzzy index (non-alias entries only, lazy _peqs)
            self._bare_key_to_ids = {k: tuple(v) if len(v) == 1 else tuple(sorted(v))
                                     for k, v in bare_key_to_ids.items()}
            bare_keys = list(self._bare_key_to_ids.keys())
            self._bare_keys = bare_keys
            self._bare_to_u = {k: u for u, k in enumerate(bare_keys)}
            self._peqs = [None] * len(bare_keys)
            mask_fn = Solution._char_mask
            self._masks = [mask_fn(k) for k in bare_keys]
            self._lens = [len(k) for k in bare_keys]
            self._max_bare_len = max(self._lens) if self._lens else 0

            by_len = defaultdict(list)
            for u, L in enumerate(self._lens):
                by_len[L].append(u)
            self._by_len = dict(by_len)

            self._is_large = len(bare_keys) > 200
            self._has_chunk4 = False
            if self._is_large:
                del1 = defaultdict(list)
                left_exact = defaultdict(list)
                left_exact1 = defaultdict(list)
                right_exact = defaultdict(list)
                right_del1 = defaultdict(list)
                build_chunk4 = (role != "street")
                chunk4 = defaultdict(list) if build_chunk4 else None
                for u, key in enumerate(bare_keys):
                    L = len(key)
                    if L >= 2:
                        prev = ""
                        for i in range(L):
                            ch = key[i]
                            if ch != prev:
                                del1[key[:i] + key[i + 1:]].append(u)
                            prev = ch
                    if L >= 6:
                        mid = L // 2
                        left_exact[(L, key[:mid])].append(u)
                        left_exact1[(L, key[:mid - 1])].append(u)
                        right = key[mid:]
                        right_exact[(L, right)].append(u)
                        prev = ""
                        for i in range(len(right)):
                            ch = right[i]
                            if ch != prev:
                                right_del1[(L, right[:i] + right[i + 1:])].append(u)
                            prev = ch
                    if build_chunk4 and L >= 14:
                        b1 = L // 4
                        b2 = L // 2
                        b3 = (3 * L) // 4
                        chunk4[(L, 0, key[:b1])].append(u)
                        chunk4[(L, 1, key[b1:b2])].append(u)
                        chunk4[(L, 2, key[b2:b3])].append(u)
                        chunk4[(L, 3, key[b3:])].append(u)
                self._del1 = dict(del1)
                self._left_exact = dict(left_exact)
                self._left_exact1 = dict(left_exact1)
                self._right_exact = dict(right_exact)
                self._right_del1 = dict(right_del1)
                self._chunk4 = dict(chunk4) if build_chunk4 else None
                self._has_chunk4 = build_chunk4

        def exact(self, key):
            return self.key_ids.get(key, ())

        def _u_hits_to_entries(self, u_dist):
            out = {}
            bare_keys = self._bare_keys
            bmap = self._bare_key_to_ids
            for u, d in u_dist.items():
                for idx in bmap[bare_keys[u]]:
                    old = out.get(idx)
                    if old is None or d < old:
                        out[idx] = d
            return list(out.items())

        def _get_peq(self, u):
            peq = self._peqs[u]
            if peq is None:
                peq = Solution._make_peq(self._bare_keys[u])
                self._peqs[u] = peq
            return peq

        def _search_small(self, key, k, deadline=None):
            m = len(key)
            qmask = Solution._char_mask(key)
            masks = self._masks
            by_len = self._by_len
            u_dist = {}
            for L in range(max(1, m - k), m + k + 1):
                bucket = by_len.get(L)
                if not bucket:
                    continue
                for u in bucket:
                    um = masks[u]
                    if ((um & ~qmask).bit_count() > k
                            or (qmask & ~um).bit_count() > k):
                        continue
                    d = Solution._osa_bitpar(self._get_peq(u), L, key)
                    if d <= k:
                        u_dist[u] = d
            return self._u_hits_to_entries(u_dist)

        def _search_k1(self, key):
            m = len(key)
            bare_to_u = self._bare_to_u
            del1 = self._del1
            lens = self._lens
            u_dist = {}

            if m <= 2:
                by_len = self._by_len
                for L in range(max(1, m - 1), m + 2):
                    bucket = by_len.get(L)
                    if not bucket:
                        continue
                    for u in bucket:
                        d = Solution._osa_bitpar(self._get_peq(u), L, key)
                        if d <= 1:
                            old = u_dist.get(u)
                            if old is None or d < old:
                                u_dist[u] = d
                return u_dist

            # 1) 1 insertion in bare key (= 1 deletion in query)
            lst = del1.get(key)
            if lst:
                for u in lst:
                    u_dist[u] = 1

            # 2) 1 deletion in bare key (= 1 insertion in query) & 1 substitution
            prev = ""
            for i in range(m):
                ch = key[i]
                if ch != prev:
                    qd = key[:i] + key[i + 1:]
                    u = bare_to_u.get(qd)
                    if u is not None:
                        u_dist[u] = 1
                    lst = del1.get(qd)
                    if lst:
                        for u in lst:
                            if lens[u] == m and u not in u_dist:
                                if Solution._osa_bitpar(self._get_peq(u), m, key) <= 1:
                                    u_dist[u] = 1
                prev = ch

            # 3) 1 adjacent swap in query
            for i in range(m - 1):
                if key[i] != key[i + 1]:
                    qs = key[:i] + key[i + 1] + key[i] + key[i + 2:]
                    u = bare_to_u.get(qs)
                    if u is not None:
                        u_dist[u] = 1
            return u_dist

        def _search_k2(self, key, deadline=None):
            m = len(key)
            qmask = Solution._char_mask(key)
            masks = self._masks
            left_exact = self._left_exact
            left_exact1 = self._left_exact1
            right_exact = self._right_exact
            right_del1 = self._right_del1
            by_len = self._by_len
            u_dist = {}
            checks = 0

            for L in range(max(1, m - 2), m + 3):
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                if L < 6:
                    bucket = by_len.get(L)
                    if not bucket:
                        continue
                    for u in bucket:
                        um = masks[u]
                        if ((um & ~qmask).bit_count() > 2
                                or (qmask & ~um).bit_count() > 2):
                            continue
                        d = Solution._osa_bitpar(self._get_peq(u), L, key)
                        if d <= 2:
                            old = u_dist.get(u)
                            if old is None or d < old:
                                u_dist[u] = d
                    continue

                mid = L // 2
                rlen = L - mid
                cands = set()

                # 1) right exact
                if 0 < rlen <= m:
                    lst = right_exact.get((L, key[m - rlen:]))
                    if lst:
                        cands.update(lst)

                # 2) suffix len rlen - 1 -> right_del1
                s_len = rlen - 1
                if 0 < s_len <= m:
                    lst = right_del1.get((L, key[m - s_len:]))
                    if lst:
                        cands.update(lst)

                # 3) suffix len rlen -> del1 of qs in right_del1; swap1 of qs in right_exact
                s_len = rlen
                if 0 < s_len <= m:
                    qs = key[m - s_len:]
                    prev = ""
                    for i in range(s_len):
                        ch = qs[i]
                        if ch != prev:
                            lst = right_del1.get((L, qs[:i] + qs[i + 1:]))
                            if lst:
                                cands.update(lst)
                        prev = ch
                    for i in range(s_len - 1):
                        if qs[i] != qs[i + 1]:
                            lst = right_exact.get((L, qs[:i] + qs[i + 1] + qs[i] + qs[i + 2:]))
                            if lst:
                                cands.update(lst)

                # 4) suffix len rlen + 1 -> del1 of qs in right_exact
                s_len = rlen + 1
                if 0 < s_len <= m:
                    qs = key[m - s_len:]
                    prev = ""
                    for i in range(s_len):
                        ch = qs[i]
                        if ch != prev:
                            lst = right_exact.get((L, qs[:i] + qs[i + 1:]))
                            if lst:
                                cands.update(lst)
                        prev = ch

                # 5) left exact
                if mid <= m:
                    lst = left_exact.get((L, key[:mid]))
                    if lst:
                        cands.update(lst)

                # 6) left_exact1 (cross-boundary swap + at most 1 edit in right)
                if mid - 1 <= m:
                    lst = left_exact1.get((L, key[:mid - 1]))
                    if lst:
                        cands.update(lst)

                for u in cands:
                    checks += 1
                    if (deadline is not None and (checks & 255) == 0
                            and time.perf_counter() >= deadline):
                        break
                    um = masks[u]
                    if ((um & ~qmask).bit_count() > 2
                            or (qmask & ~um).bit_count() > 2):
                        continue
                    d = Solution._osa_bitpar(self._get_peq(u), L, key)
                    if d <= 2:
                        old = u_dist.get(u)
                        if old is None or d < old:
                            u_dist[u] = d
            return u_dist

        def _search_k3(self, key, deadline=None):
            if not self._has_chunk4:
                return {}
            m = len(key)
            if m < 14:
                return {}
            qmask = Solution._char_mask(key)
            masks = self._masks
            chunk4 = self._chunk4
            u_dist = {}
            checks = 0
            for L in range(max(14, m - 3), m + 4):
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                b1 = L // 4
                b2 = L // 2
                b3 = (3 * L) // 4
                cands = set()
                if b1 <= m:
                    lst = chunk4.get((L, 0, key[:b1]))
                    if lst:
                        cands.update(lst)
                clen1 = b2 - b1
                for delta in range(-3, 4):
                    s = b1 + delta
                    if 0 <= s and s + clen1 <= m:
                        lst = chunk4.get((L, 1, key[s:s + clen1]))
                        if lst:
                            cands.update(lst)
                clen2 = b3 - b2
                for delta in range(-3, 4):
                    s = b2 + delta
                    if 0 <= s and s + clen2 <= m:
                        lst = chunk4.get((L, 2, key[s:s + clen2]))
                        if lst:
                            cands.update(lst)
                clen3 = L - b3
                if 0 < clen3 <= m:
                    lst = chunk4.get((L, 3, key[m - clen3:]))
                    if lst:
                        cands.update(lst)
                for u in cands:
                    checks += 1
                    if (deadline is not None and (checks & 255) == 0
                            and time.perf_counter() >= deadline):
                        break
                    um = masks[u]
                    if ((um & ~qmask).bit_count() > 3
                            or (qmask & ~um).bit_count() > 3):
                        continue
                    d = Solution._osa_bitpar(self._get_peq(u), L, key)
                    if d <= 3:
                        old = u_dist.get(u)
                        if old is None or d < old:
                            u_dist[u] = d
            return u_dist

        def search(self, key, k, deadline=None, stop_at_first_dist=True):
            """Return [(entry_index, distance)] against bare non-alias keys."""
            if not key:
                return []
            if stop_at_first_dist:
                ids = self._bare_key_to_ids.get(key)
                if ids:
                    return [(i, 0) for i in ids]
            if k <= 0:
                ids = self._bare_key_to_ids.get(key)
                return [(i, 0) for i in ids] if ids else []
            if not self._is_large:
                return self._search_small(key, k, deadline)

            u_dist = self._search_k1(key)
            if u_dist and stop_at_first_dist:
                return self._u_hits_to_entries(u_dist)
            if k >= 2 and (not u_dist or not stop_at_first_dist):
                if deadline is None or time.perf_counter() < deadline:
                    hits2 = self._search_k2(key, deadline)
                    if stop_at_first_dist:
                        u_dist = hits2
                    else:
                        for u, d in hits2.items():
                            old = u_dist.get(u)
                            if old is None or d < old:
                                u_dist[u] = d
                if u_dist and stop_at_first_dist:
                    return self._u_hits_to_entries(u_dist)
            if k >= 3 and (not u_dist or not stop_at_first_dist):
                if deadline is None or time.perf_counter() < deadline:
                    hits3 = self._search_k3(key, deadline)
                    if stop_at_first_dist:
                        u_dist = hits3
                    else:
                        for u, d in hits3.items():
                            old = u_dist.get(u)
                            if old is None or d < old:
                                u_dist[u] = d
            if not stop_at_first_dist:
                u_exact = self._bare_to_u.get(key)
                if u_exact is not None:
                    u_dist[u_exact] = 0
            return self._u_hits_to_entries(u_dist)

        def initial_matches(self, text):
            ini = Solution._initialism_of_text(text)
            if not ini:
                return []
            return list(self.initial_map.get(ini, ()))

        def reverse_initial_matches(self, text):
            words = [w for _, _, w in Solution._tokenize(text)
                     if any(c.isalpha() for c in w)]
            if len(words) < 2:
                return []
            ini = "".join(Solution._ascii_key(w)[0] for w in words)
            if not (2 <= len(ini) <= 5) or not ini.isalpha():
                return []
            return list(self.reverse_initial.get(ini, ()))

    class _Match:
        __slots__ = ("name", "dist", "removed", "chars", "is_alias",
                     "quality", "text", "raw_seg")

        def __init__(self, name, dist, removed, chars, is_alias, quality,
                     text, raw_seg=""):
            self.name = name
            self.dist = dist
            self.removed = removed
            self.chars = chars
            self.is_alias = is_alias
            self.quality = quality
            self.text = text
            self.raw_seg = raw_seg

    # ------------------------------------------------------------ static helpers
    @staticmethod
    @lru_cache(maxsize=65536)
    def _tokenize(text):
        toks = []
        for m in Solution._RE_ALNUM.finditer(text):
            w = m.group()
            s = m.start()
            e = m.end()
            if (len(w) == 1 or w[0].isdigit() or w.islower() or w.isupper()
                    or (w[0].isupper() and w[1:].islower())):
                toks.append((s, e, w))
            else:
                start = 0
                for j in range(1, len(w)):
                    if w[j].isupper() and w[j - 1].islower():
                        toks.append((s + start, s + j, w[start:j]))
                        start = j
                toks.append((s + start, e, w[start:]))
        return toks

    @staticmethod
    @lru_cache(maxsize=65536)
    def _ascii_key(tok):
        out = tok.lower().translate(Solution._VN_ASCII_TABLE)
        if out.isascii():
            return out
        return "".join(c for c in unicodedata.normalize("NFD", out)
                       if not unicodedata.combining(c))

    @staticmethod
    def _get_tone_fix():
        if Solution._TONE_FIX is None:
            d = {}
            for base, marks in (("a", "àáảãạ"), ("e", "èéẻẽẹ"), ("y", "ỳýỷỹỵ")):
                first = "u" if base == "y" else "o"
                first_marked = "ùúủũụ" if base == "y" else "òóỏõọ"
                for m, fm in zip(marks, first_marked):
                    d[first + m] = fm + base
            Solution._TONE_FIX = d
        return Solution._TONE_FIX

    @staticmethod
    def _accent_key(tok):
        tok = tok.lower()
        if len(tok) >= 2:
            fixed = Solution._get_tone_fix().get(tok[-2:])
            if fixed:
                return tok[:-2] + fixed
        return tok

    @staticmethod
    @lru_cache(maxsize=65536)
    def _key(text):
        parts = []
        ascii_fn = Solution._ascii_key
        for _, _, t in Solution._tokenize(text):
            ak = ascii_fn(t)
            if (len(ak) >= 2 and ak[-1] == "y"
                    and (ak[-2] in "bcdghklmnpqrstvx"
                         or (len(ak) >= 3 and ak[-3:-1] == "qu"))
                    and ak.isalpha()):
                ak = ak[:-1] + "i"
            parts.append(ak)
        return "".join(parts)

    @staticmethod
    @lru_cache(maxsize=65536)
    def _acc(text):
        return " ".join(Solution._accent_key(t)
                        for _, _, t in Solution._tokenize(text))

    @staticmethod
    def _num_key(key):
        return Solution._RE_LEADING_ZEROS.sub(r"\1", key)

    @staticmethod
    def _dedup_key(key):
        return Solution._RE_REPEAT_ALPHA.sub(r"\1", key)

    @staticmethod
    def _telex_to_ascii_token(tok):
        if len(tok) <= 5 and tok.isalpha() and tok.isupper():
            return Solution._ascii_key(tok)
        s = Solution._ascii_key(tok)
        if not s or not s.isalpha():
            return s
        s = (s.replace("dd", "d")
              .replace("aa", "a")
              .replace("ee", "e")
              .replace("oo", "o")
              .replace("aw", "a")
              .replace("ow", "o")
              .replace("uw", "u"))
        # Standalone w -> u after a consonant or at start
        if "w" in s:
            out = []
            for i, c in enumerate(s):
                if c == "w" and (i == 0 or s[i - 1] not in "aou"):
                    out.append("u")
                elif c != "w":
                    out.append(c)
            s = "".join(out)
        # Mid-syllable tone key before valid Vietnamese coda
        s = Solution._RE_TELEX_MID_TONE.sub(r"\1", s)
        # Trailing tone key (s, f, r, x, j are never valid VN codas)
        if len(s) >= 2 and s[-1] in "sfrxj" and any(c in "aeiouy" for c in s[:-1]):
            s = s[:-1]
        return s

    @staticmethod
    def _telex_key(text):
        return "".join(Solution._telex_to_ascii_token(t)
                       for _, _, t in Solution._tokenize(text))

    @staticmethod
    def _char_mask(s):
        mask = 0
        for c in s:
            o = ord(c)
            if 97 <= o <= 122:
                mask |= 1 << (o - 97)
            elif 48 <= o <= 57:
                mask |= 1 << (o - 22)
        return mask

    @staticmethod
    def _accent_sim(a, b):
        if a == b:
            return 1.0
        if not a or not b:
            return 0.0
        return SequenceMatcher(None, a, b).ratio()

    @staticmethod
    def _make_peq(s):
        peq = {}
        for i, c in enumerate(s):
            peq[c] = peq.get(c, 0) | (1 << i)
        return peq

    @staticmethod
    def _osa_bitpar(peq, m, t):
        if m == 0:
            return len(t)
        full = (1 << m) - 1
        vp, vn, d0, pm_old, dist, top = full, 0, 0, 0, m, 1 << (m - 1)
        for ch in t:
            pm = peq.get(ch, 0)
            tr = (((~d0) & pm) << 1) & pm_old
            d0 = ((((pm & vp) + vp) ^ vp) | pm | vn | tr) & full
            hp = (vn | ~(d0 | vp)) & full
            hn = d0 & vp
            if hp & top:
                dist += 1
            elif hn & top:
                dist -= 1
            hp = ((hp << 1) | 1) & full
            hn = (hn << 1) & full
            vp = (hn | ~(d0 | hp)) & full
            vn = hp & d0
            pm_old = pm
        return dist

    @staticmethod
    def _is_abbrev_input(text):
        toks = [t for _, _, t in Solution._tokenize(text)
                if any(c.isalpha() for c in t)]
        if not toks:
            return False
        if any(any(c.isdigit() for c in t) for t in toks):
            return False
        if not all(all(c.isupper() for c in t if c.isalpha()) for t in toks):
            return False
        if len(toks) == 1:
            return 2 <= len(toks[0]) <= 5
        return all(len(t) == 1 for t in toks) and 2 <= len(toks) <= 5

    @staticmethod
    def _is_district_marker(toks, i):
        if i < 0 or i >= len(toks):
            return False
        low = toks[i].casefold()
        if low in Solution._ACCENT_GUARD_WORDS:
            return False
        if low in ("quận", "quan", "huyện", "huyen", "tx", "thịxã", "thixa"):
            return True
        if low in ("thị", "thi") and i + 1 < len(toks):
            nxt = toks[i + 1].casefold()
            if nxt not in Solution._ACCENT_GUARD_WORDS and nxt in ("xã", "xa"):
                return True
        return False

    @staticmethod
    def _is_city_marker(toks, i):
        if i < 0 or i >= len(toks):
            return False
        low = toks[i].casefold()
        if low in Solution._ACCENT_GUARD_WORDS:
            return False
        if low in ("tp", "thànhphố", "thanhpho"):
            return True
        if low in ("thành", "thanh") and i + 1 < len(toks):
            nxt = toks[i + 1].casefold()
            if nxt in ("phố", "pho"):
                return True
        return False

    @staticmethod
    def _is_abbrev_district_marker(toks, i):
        if i < 0 or i + 1 >= len(toks):
            return False
        tok = toks[i]
        return len(tok) == 1 and tok in "QH"

    @staticmethod
    def _is_ward_marker_tok(toks, i):
        if i < 0 or i >= len(toks):
            return False
        tok = toks[i]
        low = tok.casefold()
        if low in Solution._ACCENT_GUARD_WORDS:
            return False
        nxt = toks[i + 1].casefold() if i + 1 < len(toks) else ""
        if low in ("phường", "phuong", "xã", "xa", "p", "x", "f", "tt"):
            return True
        if low in ("thị", "thi") and nxt in ("trấn", "tran"):
            return True
        if low in ("đặc", "dac") and nxt == "khu":
            return True
        if low.startswith(("phường", "phuong", "xã", "thịtrấn", "thitran",
                           "đặckhu", "dackhu")):
            return True
        if len(tok) >= 2 and tok[1].isalpha() and tok[1].isupper() and tok[0] in "PpXxFf":
            return True
        return False

    @staticmethod
    def _is_prov_marker_tok(toks, i):
        if i < 0 or i >= len(toks):
            return False
        tok = toks[i]
        low = tok.casefold()
        if low in Solution._ACCENT_GUARD_WORDS:
            return False
        nxt = toks[i + 1].casefold() if i + 1 < len(toks) else ""
        if low in ("tỉnh", "tinh", "tp", "t"):
            return True
        if low in ("thành", "thanh") and nxt in ("phố", "pho"):
            return True
        if low.startswith(("tỉnh", "tinh", "thànhphố", "thanhpho")) and len(low) > 3:
            return True
        if low.startswith("tp") and len(low) > 2:
            return True
        if len(tok) >= 2 and tok[1].isalpha() and tok[1].isupper() and tok[0] in "Tt":
            return True
        return False

    @staticmethod
    def _is_street_marker_tok(toks, i):
        if i < 0 or i >= len(toks):
            return False
        low = toks[i].casefold()
        if low in Solution._ACCENT_GUARD_WORDS:
            return False
        return low in Solution._STRICT_STREET_TYPE_WORDS

    @staticmethod
    def _extract_ward_kind(text):
        toks = [t for _, _, t in Solution._tokenize(text)]
        if not toks:
            return None
        raw = toks[0]
        low = raw.casefold()
        if low in Solution._ACCENT_GUARD_WORDS:
            return None
        nxt = toks[1].casefold() if len(toks) > 1 else ""
        if (low in ("phường", "phuong", "p", "f")
                or low.startswith(("phường", "phuong"))
                or (len(raw) > 1 and raw[0] in "PpFf" and raw[1].isupper())):
            return "phường"
        if (low in ("xã", "xa", "x")
                or low.startswith("xã")
                or (len(raw) > 1 and raw[0] in "Xx" and raw[1].isupper())):
            return "xã"
        if (low in ("tt", "thịtrấn", "thitran")
                or (low in ("thị", "thi") and nxt in ("trấn", "tran"))
                or low.startswith(("thịtrấn", "thitran"))):
            return "thị trấn"
        if (low == "đặckhu" or low == "dackhu"
                or (low in ("đặc", "dac") and nxt == "khu")
                or low.startswith(("đặckhu", "dackhu"))):
            return "đặc khu"
        return None

    @staticmethod
    def _role_prefix_bonus(text, role):
        toks = [t for _, _, t in Solution._tokenize(text)]
        if not toks:
            return 0.0
        first = toks[0]
        low = first.casefold()
        if low in Solution._ACCENT_GUARD_WORDS:
            return 0.0
        if role == "street":
            if any(c.isdigit() for c in first):
                return 2.0
            if low in Solution._STREET_REMOVABLE:
                return 2.0
        elif role == "ward":
            if Solution._is_ward_marker_tok(toks, 0):
                return 2.0
        elif role == "province":
            if Solution._is_prov_marker_tok(toks, 0):
                return 2.0
        return 0.0

    @staticmethod
    def _role_type_penalty(text, role, entry_name):
        et = entry_name.casefold()
        if role == "ward":
            if et.startswith("phường "):
                entry_type = "phường"
            elif et.startswith("xã "):
                entry_type = "xã"
            elif et.startswith("thị trấn "):
                entry_type = "thị trấn"
            elif et.startswith("đặc khu "):
                entry_type = "đặc khu"
            else:
                return 0
            input_type = Solution._extract_ward_kind(text)
            if input_type is None:
                return 0
            return 0 if input_type == entry_type else 1
        if role == "province":
            if et.startswith("thành phố "):
                entry_type = "thành phố"
            elif et.startswith("tỉnh "):
                entry_type = "tỉnh"
            else:
                return 0
            toks = [t for _, _, t in Solution._tokenize(text)]
            if not toks:
                return 0
            raw = toks[0]
            low = raw.casefold()
            if low in Solution._ACCENT_GUARD_WORDS:
                return 0
            nxt = toks[1].casefold() if len(toks) > 1 else ""
            if (low in ("tp", "thànhphố", "thanhpho")
                    or (low in ("thành", "thanh") and nxt in ("phố", "pho"))
                    or low.startswith(("tp", "thànhphố", "thanhpho"))):
                input_type = "thành phố"
            elif (low in ("t", "tỉnh", "tinh")
                  or low.startswith(("tỉnh", "tinh"))
                  or (len(raw) > 1 and raw[0] in "Tt" and raw[1].isupper())):
                input_type = "tỉnh"
            else:
                return 0
            return 0 if input_type == entry_type else 1
        return 0

    @staticmethod
    def _prefix_mismatch(cand, entry_name, role):
        if role != "street":
            return 0
        ctoks = [t for _, _, t in Solution._tokenize(cand)]
        if len(ctoks) < 2:
            return 0
        first = ctoks[0].casefold()
        if first not in Solution._STREET_TYPE_WORDS:
            return 0
        etoks = [t for _, _, t in Solution._tokenize(entry_name)]
        if not etoks:
            return 0
        return 0 if etoks[0].casefold() == first else 1

    @staticmethod
    def _iy_variants(s):
        out = {s}
        for table in (Solution._Y_TO_I, Solution._I_TO_Y):
            words = []
            for w in s.split(" "):
                lw = w.lower()
                if (len(w) >= 2 and lw[-1] in table
                        and (lw[-2] in Solution._CONSONANTS
                             or lw[-3:-1] == "qu")
                        and w[:-1].isalpha()):
                    w = w[:-1] + table[lw[-1]]
                words.append(w)
            out.add(" ".join(words))
        return out

    @staticmethod
    def _max_dist(n, role=""):
        if n <= 3:
            return 1 if (role == "province" and n == 3) else 0
        if n <= 7:
            return 1
        if n <= 13:
            return 2
        return 3

    @staticmethod
    def _initialism_of_name(name):
        ascii_fn = Solution._ascii_key
        chars = []
        for _, _, w in Solution._tokenize(name):
            if not w.isdigit():
                c = ascii_fn(w)[0]
                if not c.isalpha():
                    return None
                chars.append(c)
                if len(chars) > 5:
                    return None
        return "".join(chars) if len(chars) >= 2 else None

    @staticmethod
    def _initialism_of_text(text):
        words = [w for _, _, w in Solution._tokenize(text) if any(c.isalpha() for c in w)]
        if not words:
            return None
        if len(words) == 1:
            ini = Solution._ascii_key(words[0])
        else:
            ini = "".join(Solution._ascii_key(w)[0] for w in words)
        return ini if 2 <= len(ini) <= 5 and ini.isalpha() else None

    @staticmethod
    def _split_prefix(name, prefixes):
        if not name:
            return "", name
        meta = Solution._PREFIX_META.get(prefixes)
        if meta is not None:
            first_chars, entries = meta
            if name[0].casefold() not in first_chars:
                return "", name
            name_cf = name.casefold()
            for pref, pref_cf, plen, has_dot in entries:
                if not name_cf.startswith(pref_cf):
                    continue
                rest = name[plen:]
                if not rest:
                    continue
                if rest[0].isspace():
                    return pref, rest.lstrip()
                if has_dot or rest[0].isupper():
                    return pref, rest
            return "", name
        name_cf = name.casefold()
        for pref in sorted(prefixes, key=len, reverse=True):
            if not name_cf.startswith(pref.casefold()):
                continue
            rest = name[len(pref):]
            if not rest:
                continue
            if rest[0].isspace():
                return pref, rest.lstrip()
            if pref.endswith(".") or rest[0].isupper():
                return pref, rest
        return "", name

    @staticmethod
    def _abbreviation_key(name):
        if not name or len(name) > 9 or not name[0].isupper():
            return None
        toks = [t for _, _, t in Solution._tokenize(name) if any(c.isalpha() for c in t)]
        if not toks:
            return None
        if any(any(c.isdigit() for c in t) for t in toks):
            return None
        if not all(all(c.isupper() for c in t if c.isalpha()) for t in toks):
            return None
        if len(toks) == 1:
            if not (2 <= len(toks[0]) <= 5):
                return None
        elif any(len(t) != 1 for t in toks):
            return None
        k = "".join(Solution._ascii_key(t) for t in toks)
        if not (2 <= len(k) <= 5) or not k.isalpha():
            return None
        return k

    @staticmethod
    def _province_variants(base, is_city):
        out = {base}
        if is_city:
            prefixes = ("Thành phố", "TP.", "TP", "Tp.", "Tp")
        else:
            prefixes = ("Tỉnh", "T.", "T")
        for p in prefixes:
            out.add(p + " " + base)
            out.add(p + base)
        return out

    @staticmethod
    def _ward_variants(base, prefix_type):
        table = {
            "phường": ("Phường", "P.", "P", "F.", "F"),
            "xã": ("Xã", "X.", "X"),
            "thị trấn": ("Thị trấn", "TT.", "TT"),
            "đặc khu": ("Đặc khu",),
        }
        out = {base}
        for p in table.get(prefix_type, ()):
            out.add(p + " " + base)
            out.add(p + base)
        return out

    @staticmethod
    def _street_variants(base, street_type):
        table = {
            "Đường": ("Đường",), "Phố": ("Phố",), "Ngõ": ("Ngõ",),
            "Hẻm": ("Hẻm",), "Ngách": ("Ngách",), "Kiệt": ("Kiệt",),
        }
        out = {base}
        for p in table.get(street_type, ()):
            out.add(p + " " + base)
            out.add(p + base)
        return out

    @staticmethod
    def _district_group_starts(toks, start=0, end=None):
        end = len(toks) if end is None else end
        out = []
        for i in range(max(0, start), min(len(toks), end)):
            if not Solution._is_district_marker(toks, i):
                continue
            if i > 0 and Solution._is_district_marker(toks, i - 1):
                continue
            out.append(i)
        return out

    @staticmethod
    def _looks_district(text):
        toks = [t for _, _, t in Solution._tokenize(text)]
        return bool(toks) and Solution._is_district_marker(toks, 0)

    @staticmethod
    def _looks_city_admin(text):
        toks = [t for _, _, t in Solution._tokenize(text)]
        return bool(toks) and Solution._is_city_marker(toks, 0)

    @staticmethod
    def _phone_digits_valid(raw_phone):
        digits = "".join(c for c in raw_phone if c.isdigit())
        if digits.startswith("84"):
            return 10 <= len(digits) <= 12
        if digits.startswith("0"):
            return 9 <= len(digits) <= 11
        return False

    # ------------------------------------------------------------ init
    def __init__(self, list_province, list_ward, list_street):
        self.list_province = list(dict.fromkeys(x.strip() for x in list_province if x and x.strip()))
        self.list_ward = list(dict.fromkeys(x.strip() for x in list_ward if x and x.strip()))
        self.list_street = list(dict.fromkeys(x.strip() for x in list_street if x and x.strip()))

        self._default = {"province": None, "ward": None, "street": None}
        self._deadline = None
        self._outer_deadline = None

        prov_aliases, prov_amb = self._make_province_aliases()
        ward_aliases = self._make_ward_aliases()
        street_aliases = self._make_street_aliases()

        self._index = {
            "province": self._FastIndex(self.list_province, prov_aliases, prov_amb, "province"),
            "ward": self._FastIndex(self.list_ward, ward_aliases, (), "ward"),
            "street": self._FastIndex(self.list_street, street_aliases, (), "street"),
        }

        self._build_admin_ward_maps()
        self._build_province_label_map()

    def _build_admin_ward_maps(self):
        cache = Solution._ADMIN_WARD_MAPS_CACHE
        if cache is None:
            typed_acc = {}
            acc_map = {}
            typed_key = {}
            key_map = {}
            known_keys = set()

            for line in self._ADMIN_WARDS.strip().splitlines():
                if not line.strip() or "\t" not in line:
                    continue
                prov, wards = line.split("\t", 1)
                prov = prov.strip()
                for full in wards.split("|"):
                    full = full.strip()
                    if not full:
                        continue
                    low_full = full.casefold()
                    base = full
                    kind = "phường"
                    for prefix, k in (("phường ", "phường"), ("xã ", "xã"),
                                      ("thị trấn ", "thị trấn"),
                                      ("đặc khu ", "đặc khu")):
                        if low_full.startswith(prefix):
                            base = full[len(prefix):]
                            kind = k
                            break
                    acc_base = self._acc(base)
                    if acc_base:
                        typed_acc.setdefault((kind, acc_base), set()).add(prov)
                        acc_map.setdefault(acc_base, set()).add(prov)
                    for variant in self._iy_variants(base):
                        kb = self._key(variant)
                        if kb:
                            typed_key.setdefault((kind, kb), set()).add(prov)
                            key_map.setdefault(kb, set()).add(prov)
                            known_keys.add(kb)
            cache = (typed_acc, acc_map, typed_key, key_map, known_keys)
            Solution._ADMIN_WARD_MAPS_CACHE = cache

        (self._typed_acc_ward_to_provs,
         self._acc_ward_to_provs,
         self._typed_key_ward_to_provs,
         self._key_ward_to_provs,
         self._known_admin_ward_keys) = cache

    def _build_province_label_map(self):
        labels = set(self.list_province)
        short_to_label = {}
        label_to_short = {}
        index = self._index["province"]
        for short in self._PROVINCE_SHORTS:
            variants = (set(self._province_variants(short, True))
                        | set(self._province_variants(short, False)))
            variants.add(short)
            for alias in self._PROVINCE_ALIASES.get(short, ()):
                if self._key(alias) != "dn":
                    variants.add(alias)
            for variant in variants:
                for idx in index.exact(self._key(variant)):
                    name = index.entries[idx][0]
                    if name in labels:
                        short_to_label.setdefault(short, name)
                        label_to_short[name] = short
                        break
                if short in short_to_label:
                    break
        # Also map any remaining labels by stripped base
        for name in self.list_province:
            if name not in label_to_short:
                _, base = self._split_prefix(name, self._STRIP_PROVINCE)
                bk = self._key(base)
                for short in self._PROVINCE_SHORTS:
                    if self._key(short) == bk:
                        label_to_short[name] = short
                        short_to_label.setdefault(short, name)
                        break
        self._province_label_by_short = short_to_label
        self._prov_label_to_short = label_to_short

    def _lookup_ward_provinces(self, ward_name, ward_raw_text=""):
        if not ward_name:
            return set()
        # Extract kind from raw input first, then from the list entry itself
        kind = self._extract_ward_kind(ward_raw_text) if ward_raw_text else None
        if kind is None:
            kind = self._extract_ward_kind(ward_name)
        _, base = self._split_prefix(ward_name, self._STRIP_WARD)
        if not base:
            base = ward_name
        acc_base = self._acc(base)
        key_base = self._key(base)
        if kind and acc_base:
            s = self._typed_acc_ward_to_provs.get((kind, acc_base))
            if s:
                return s
        if acc_base:
            s = self._acc_ward_to_provs.get(acc_base)
            if s:
                return s
        if kind and key_base:
            s = self._typed_key_ward_to_provs.get((kind, key_base))
            if s:
                return s
        if key_base:
            s = self._key_ward_to_provs.get(key_base)
            if s:
                return s
        return set()

    def _ward_prov_consistency(self, ward_name, prov_name, ward_raw_text=""):
        if not ward_name or not prov_name:
            return 0
        provs = self._lookup_ward_provinces(ward_name, ward_raw_text)
        if not provs:
            return 0
        pshort = self._prov_label_to_short.get(prov_name)
        if not pshort:
            return 0
        return 1 if pshort in provs else -1

    def _infer_province_from_ward(self, out, ward_raw_text=""):
        if out.get("province") is not None or not out.get("ward"):
            return out
        provs = self._lookup_ward_provinces(out["ward"], ward_raw_text)
        if not provs:
            return out
        labels = {self._province_label_by_short[p]
                  for p in provs if p in self._province_label_by_short}
        if len(labels) == 1:
            out["province"] = next(iter(labels))
        return out

    def _make_province_aliases(self):
        specs = []
        amb_specs = []
        forms = {}
        key_identity = {}

        def register(identity, base, is_city):
            variants = self._province_variants(base, is_city)
            forms.setdefault(identity, set()).update(variants)
            for variant in variants:
                k = self._key(variant)
                if k and k not in key_identity:
                    key_identity[k] = identity

        for short in self._PROVINCE_SHORTS:
            register(short, short, short in self._CITY_SHORTS)
        for target, aliases in self._PROVINCE_ALIASES.items():
            is_city = target in self._CITY_SHORTS
            if target not in forms:
                register(target, target, is_city)
            for alias in aliases:
                if self._key(alias) == "dn":
                    continue
                register(target, alias, is_city)

        resolved = []
        present = {}
        for name in self.list_province:
            whole_key = self._key(name)
            identity = key_identity.get(whole_key)
            prefix, base = self._split_prefix(name, self._STRIP_PROVINCE)
            if identity is None and base != name:
                identity = key_identity.get(self._key(base))
            if identity is None:
                identity = base if base else name
            resolved.append((name, identity, prefix, base))
            present.setdefault(identity, []).append(name)

        dn_aliases = ("ĐN", "DN", "TP.ĐN", "TP ĐN", "TPĐN", "T.ĐN", "T ĐN", "TĐN",
                      "TP.DN", "TP DN", "TPDN", "T.DN", "T DN", "TDN")
        has_danang = "Đà Nẵng" in present
        has_dongnai = "Đồng Nai" in present
        if has_danang and not has_dongnai:
            for alias in dn_aliases:
                forms.setdefault("Đà Nẵng", set()).add(alias)
                key_identity.setdefault(self._key(alias), "Đà Nẵng")
        elif has_dongnai and not has_danang:
            for alias in dn_aliases:
                forms.setdefault("Đồng Nai", set()).add(alias)
                key_identity.setdefault(self._key(alias), "Đồng Nai")
        elif has_danang and has_dongnai:
            for id_name in ("Đà Nẵng", "Đồng Nai"):
                for label in present[id_name]:
                    for alias in dn_aliases:
                        amb_specs.append((label, alias))

        for name, identity, prefix, base in resolved:
            is_city = identity in self._CITY_SHORTS
            if identity not in forms:
                if prefix:
                    low = prefix.casefold()
                    if low in ("thành phố", "tp.", "tp"):
                        is_city = True
                    elif low in ("tỉnh", "t.", "t"):
                        is_city = False
                    variants = self._province_variants(base, is_city)
                    forms[identity] = set(variants)
                    for variant in variants:
                        key_identity.setdefault(self._key(variant), identity)
                else:
                    forms[identity] = {identity}

            alias_set = set(forms.get(identity, ()))
            for alias in self._PROVINCE_ALIASES.get(identity, []):
                if self._key(alias) != "dn":
                    alias_set.add(alias)
            if base != name and base:
                base_identity = key_identity.get(self._key(base))
                if base_identity and base_identity != identity:
                    alias_set.update(forms.get(base_identity, ()))
            for alias in alias_set:
                if alias and alias != name:
                    specs.append((name, alias))
        return specs, amb_specs

    def _make_ward_aliases(self):
        specs = []
        for name in self.list_ward:
            prefix, base = self._split_prefix(name, self._STRIP_WARD)
            if not prefix:
                continue
            low = prefix.casefold()
            if low in ("phường", "p.", "p", "f.", "f"):
                prefix_type = "phường"
            elif low in ("xã", "x.", "x"):
                prefix_type = "xã"
            elif low in ("thị trấn", "tt.", "tt"):
                prefix_type = "thị trấn"
            else:
                prefix_type = "đặc khu"
            for variant in self._ward_variants(base, prefix_type):
                if variant and variant != name:
                    specs.append((name, variant))
        return specs

    def _parse_vn_num(self, text):
        t = text.strip().casefold()
        if t.isdigit():
            return int(t)
        if t in self._VN_NUM_TO_INT:
            return self._VN_NUM_TO_INT[t]
        ak = " ".join(self._ascii_key(tok) for _, _, tok in self._tokenize(t))
        return self._VN_NUM_TO_INT.get(ak)

    def _make_street_aliases(self):
        specs = []
        for name in self.list_street:
            prefix, base = self._split_prefix(name, self._STRIP_STREET)
            if prefix:
                for variant in self._street_variants(base, prefix):
                    if variant and variant != name:
                        specs.append((name, variant))
            else:
                base = name

            # Date street aliases (e.g. "2 Tháng 9", "Ba Mươi Tháng Tư", "Cách Mạng Tháng 8")
            bl = base.strip()
            bl_low = bl.casefold()
            if "tháng" in bl_low or "thang" in bl_low:
                if bl_low in ("cách mạng tháng 8", "cách mạng tháng tám",
                              "cach mang thang 8", "cach mang thang tam"):
                    specs.append((name, "CMT8"))
                    specs.append((name, "Cách Mạng Tháng 8"))
                    specs.append((name, "Cách Mạng Tháng Tám"))
                else:
                    m_thang = self._RE_DATE_THANG.match(bl)
                    if m_thang:
                        d_str, m_str = m_thang.group(1).strip(), m_thang.group(2).strip()
                        month = self._parse_vn_num(m_str)
                        day = self._parse_vn_num(d_str)
                        if month and 1 <= month <= 12:
                            if day and 1 <= day <= 31:
                                specs.append((name, f"{day}/{month}"))
                                specs.append((name, f"{day}-{month}"))
                                specs.append((name, f"{day} Tháng {month}"))
                                specs.append((name, f"{day} Tháng {self._INT_TO_VN_MONTH[month]}"))
                                specs.append((name, f"{self._INT_TO_VN_DAY[day]} Tháng {month}"))
                                specs.append((name, f"{self._INT_TO_VN_DAY[day]} Tháng {self._INT_TO_VN_MONTH[month]}"))
                                if month == 4:
                                    specs.append((name, f"{self._INT_TO_VN_DAY[day]} Tháng Bốn"))
                            else:
                                specs.append((name, f"{d_str} Tháng {month}"))
                                specs.append((name, f"{d_str} Tháng {self._INT_TO_VN_MONTH[month]}"))
                                if month == 4:
                                    specs.append((name, f"{d_str} Tháng Bốn"))
            elif bl and bl[0].isdigit() and ("/" in bl or "-" in bl):
                m_num = self._RE_DATE_NUM.match(bl)
                if m_num and not m_num.group(3):
                    day, month = int(m_num.group(1)), int(m_num.group(2))
                    if 1 <= day <= 31 and 1 <= month <= 12:
                        specs.append((name, f"{day} Tháng {month}"))
                        specs.append((name, f"{self._INT_TO_VN_DAY[day]} Tháng {self._INT_TO_VN_MONTH[month]}"))

            # Highway / road-type prefixes
            if bl_low.startswith(("quốc ", "quoc ", "tỉnh ", "tinh ",
                                  "đường tỉnh", "duong tinh",
                                  "đại lộ", "dai lo", "khu ")):
                b_words = bl.split()
                if len(b_words) >= 3:
                    w012 = " ".join(w.casefold() for w in b_words[:3])
                    rest = " ".join(b_words[3:])
                    if w012 in ("khu dân cư", "khu dan cu"):
                        specs.append((name, f"KDC {rest}"))
                    elif w012 in ("khu đô thị", "khu do thi"):
                        specs.append((name, f"KĐT {rest}"))
                        specs.append((name, f"KDT {rest}"))
                    elif w012 in ("khu công nghiệp", "khu cong nghiep"):
                        specs.append((name, f"KCN {rest}"))
                if len(b_words) >= 2:
                    w01 = " ".join(w.casefold() for w in b_words[:2])
                    rest = " ".join(b_words[2:])
                    if w01 in ("quốc lộ", "quoc lo"):
                        specs.append((name, f"QL {rest}"))
                        specs.append((name, f"QL{rest}"))
                    elif w01 in ("tỉnh lộ", "tinh lo"):
                        specs.append((name, f"TL {rest}"))
                        specs.append((name, f"TL{rest}"))
                        specs.append((name, f"ĐT {rest}"))
                        specs.append((name, f"ĐT{rest}"))
                        specs.append((name, f"DT {rest}"))
                        specs.append((name, f"DT{rest}"))
                    elif w01 in ("đường tỉnh", "duong tinh"):
                        specs.append((name, f"ĐT {rest}"))
                        specs.append((name, f"ĐT{rest}"))
                        specs.append((name, f"DT {rest}"))
                        specs.append((name, f"DT{rest}"))
                    elif w01 in ("đại lộ", "dai lo"):
                        specs.append((name, f"ĐL {rest}"))
                        specs.append((name, f"ĐL{rest}"))
                        specs.append((name, f"DL {rest}"))
                        specs.append((name, f"DL{rest}"))
        return specs

    # ------------------------------------------------------------ candidates
    def _token_removable(self, token, state, house, role=None):
        low = token.casefold()
        if low in self._ACCENT_GUARD_WORDS:
            return False
        if role == "province":
            if low in ("thành", "thanh"):
                return (len(state) > 1
                        and state[1].casefold() in ("phố", "pho"))
            return low in ("tỉnh", "tinh", "phố", "pho", "tp", "t")
        if role == "ward":
            if low in ("thị", "thi"):
                return (len(state) > 1
                        and state[1].casefold() in ("trấn", "tran"))
            if low in ("đặc", "dac"):
                return (len(state) > 1
                        and state[1].casefold() == "khu")
            return low in ("phường", "phuong", "xã", "xa", "p", "x", "f", "tt")
        # Street (or unspecified role)
        if low in self._STREET_REMOVABLE:
            return True
        if len(state) > 1:
            nxt_low = state[1].casefold()
            if ((low in ("thị", "thi") and nxt_low in ("trấn", "tran"))
                    or (low in ("thành", "thanh") and nxt_low in ("phố", "pho"))
                    or (low in ("đặc", "dac") and nxt_low == "khu")):
                return True
        if any(c.isdigit() for c in token):
            return True
        if len(token) == 1 and token.isalpha():
            if not token.isupper():
                return False
            if house:
                return True
            if len(state) > 1:
                nxt = state[1]
                if (nxt.casefold() in self._STREET_REMOVABLE
                        or any(c.isdigit() for c in nxt)):
                    return True
        return False

    def _candidates(self, text, role=None):
        """Return list of (cand, removed_tokens, removed_chars, raw, is_weak)."""
        if self._outer_out_of_time():
            return []
        results = {}

        def add_from_text(src_text, extra_removed=0):
            toks = tuple(t for _, _, t in self._tokenize(src_text))
            if not toks:
                return
            raw0 = src_text.strip()
            if not raw0.startswith(toks[0]):
                raw0 = " ".join(toks)
            origin_len = len(raw0)

            if role == "province":
                pref_by_ch = self._CHAR_PREFIXES_PROV_BY_CH
                role_rem_set = self._PROVINCE_REMOVABLE
            elif role == "ward":
                pref_by_ch = self._CHAR_PREFIXES_WARD_BY_CH
                role_rem_set = self._WARD_REMOVABLE
            else:
                pref_by_ch = self._CHAR_PREFIXES_STREET_BY_CH
                role_rem_set = self._STREET_REMOVABLE

            # Trailing street/ward cleanup variants (seeded directly into stack)
            seeds = [(toks, False, raw0, False, extra_removed)]
            if role == "street" and len(toks) >= 3:
                low_toks = [t.casefold() for t in toks]
                # Trailing "nối dài" / "kéo dài" / "mở rộng"
                if (low_toks[-2], low_toks[-1]) in (
                    ("nối", "dài"), ("noi", "dai"),
                    ("kéo", "dài"), ("keo", "dai"),
                    ("mở", "rộng"), ("mo", "rong"),
                ):
                    st = toks[:-2]
                    seeds.append((st, False, " ".join(st), False, extra_removed + 2))
                # Trailing sub-area ("tổ 5", "kp 3", "tdp 2", "khu phố ...", "khối ...", "thôn ...", "ấp ...")
                for i in range(1, len(toks)):
                    lt = low_toks[i]
                    if lt in self._ACCENT_GUARD_WORDS:
                        continue
                    if (lt in ("kp", "tdp", "khối", "khoi", "thôn", "thon", "ấp", "ap")
                            or (lt in ("tổ", "to") and i + 1 < len(toks)
                                and any(c.isdigit() for c in toks[i + 1]))
                            or (lt in ("khu", "khu") and i + 1 < len(toks)
                                and low_toks[i + 1] in ("phố", "pho"))):
                        st = toks[:i]
                        seeds.append((st, False, " ".join(st), False, extra_removed + (len(toks) - i)))
                        break
            elif role == "ward" and len(toks) >= 2:
                for i in range(1, len(toks)):
                    if (self._is_district_marker(toks, i)
                            or self._is_city_marker(toks, i)
                            or self._is_abbrev_district_marker(toks, i)):
                        st = toks[:i]
                        seeds.append((st, False, " ".join(st), False, extra_removed + (len(toks) - i)))
                        break

            stack = list(seeds)
            seen = set()
            while stack:
                state, house, raw, is_weak, rem_bias = stack.pop()
                skey = (state, house, raw, is_weak, rem_bias)
                if skey in seen:
                    continue
                seen.add(skey)
                if not state:
                    continue
                cand = " ".join(state)
                removed_tokens = len(toks) - len(state) + rem_bias
                removed_chars = max(0, origin_len - len(raw))
                ckey = (cand, raw)
                meta = (removed_tokens, removed_chars, is_weak)
                old = results.get(ckey)
                if old is None or (meta[2], meta[0], meta[1]) < (old[2], old[0], old[1]):
                    results[ckey] = meta
                if len(seen) > 400:
                    continue

                first = state[0]
                first_low = first.casefold()

                # Special numbered street fallback: "Đường 8" -> "Số 8" (only when bare code isn't exact)
                if (role == "street" and len(state) == 2
                        and first_low in self._STRICT_STREET_TYPE_WORDS
                        and self._RE_ALNUM_NUM.match(state[1])
                        and not self._index["street"].exact(self._key(state[1]))):
                    so_state = ("Số", state[1])
                    so_raw = "Số " + state[1]
                    so_cand = so_raw
                    so_meta = (removed_tokens + 1, removed_chars, False)
                    so_key = (so_cand, so_raw)
                    old_so = results.get(so_key)
                    if old_so is None or (so_meta[2], so_meta[0], so_meta[1]) < (old_so[2], old_so[0], old_so[1]):
                        results[so_key] = so_meta

                if self._token_removable(first, state, house, role):
                    new_house = (house or any(c.isdigit() for c in first)
                                 or (len(first) == 1 and first.isalpha()))
                    if raw.startswith(first):
                        new_raw = raw[len(first):].lstrip(" \t,;/-")
                    else:
                        new_raw = " ".join(state[1:])
                    stack.append((state[1:], new_house, new_raw, is_weak, rem_bias))

                # Glued house-number letter + Capitalized street ("123AQuang Trung")
                if (role == "street" and house and len(first) >= 3
                        and first[0].isupper() and first[1].isupper() and first[2].islower()):
                    rem = first[1:]
                    ns = (rem,) + state[1:]
                    nraw = rem + raw[len(first):] if raw.startswith(first) else " ".join(ns)
                    stack.append((ns, True, nraw, False, rem_bias))

                if first_low in self._ACCENT_GUARD_WORDS:
                    continue
                if first_low not in role_rem_set:
                    first_len = len(first)
                    for pref_cf, pref_len, is_short in pref_by_ch.get(first_low[0], ()):
                        if first_len > pref_len and first_low.startswith(pref_cf):
                            remainder = first[pref_len:]
                            if not any(c.isalpha() for c in remainder):
                                continue
                            weak = is_weak
                            if is_short and not remainder[0].isupper():
                                # Allow lowercase glued short prefix ONLY for exact lookup in ward/province
                                if role in ("ward", "province"):
                                    weak = True
                                else:
                                    continue
                            new_state = (remainder,) + state[1:]
                            if raw.startswith(first):
                                new_raw = remainder + raw[first_len:]
                            else:
                                new_raw = " ".join(new_state)
                            stack.append((new_state, house, new_raw, weak, rem_bias))

        add_from_text(text, 0)
        if "(" in text or "[" in text:
            no_paren = self._RE_PAREN.sub(" ", text).strip(" ,;/-")
            if no_paren and no_paren != text.strip():
                add_from_text(no_paren, 1)

        return [(cand, meta[0], meta[1], raw, meta[2])
                for (cand, raw), meta in results.items()]

    # ------------------------------------------------------------ matching a segment
    def _out_of_time(self):
        return (self._deadline is not None
                and time.perf_counter() >= self._deadline)

    def _outer_out_of_time(self):
        return (self._outer_deadline is not None
                and time.perf_counter() >= self._outer_deadline)

    def _pick_exact_or_special(self, cands, ordered, text, role, bonus,
                               hint_province=None, hint_ward=None,
                               hint_ward_raw=""):
        index = self._index[role]
        entry_meta = index.entry_meta

        def consistency_of(entry_name):
            if role == "ward" and hint_province:
                return self._ward_prov_consistency(entry_name, hint_province, text)
            if role == "province" and hint_ward:
                return self._ward_prov_consistency(hint_ward, entry_name, hint_ward_raw)
            return 0

        # 1) Exact matches
        best = None
        for cand, removed, chars, raw, is_weak in cands:
            key = self._key(cand)
            if not key:
                continue
            ids = index.exact(key)
            if not ids:
                continue
            acc = self._acc(cand)
            raw_cf = raw.strip().casefold()
            raw_nospace_val = "".join(raw.split()).casefold()
            for idx in ids:
                entry = index.entries[idx]
                entry_cf, entry_nospace = entry_meta[idx]
                mismatch = self._prefix_mismatch(cand, entry[0], role)
                type_penalty = self._role_type_penalty(text, role, entry[0])
                cons = consistency_of(entry[0])
                cons_rank = -cons  # +1 consistent -> -1 (best); -1 contradicts -> +1
                raw_exact = 0 if raw_cf == entry_cf else 1
                raw_nospace = 0 if raw_nospace_val == entry_nospace else 1
                sim = self._accent_sim(acc, entry[2])
                sort_key = (0, mismatch, type_penalty, cons_rank,
                            1 if is_weak else 0, raw_exact, raw_nospace,
                            -sim, removed, chars, 0, 1 if entry[3] else 0,
                            -len(key), idx)
                if best is None or sort_key < best[0]:
                    q = 100.0 + bonus - 0.01 * removed + (2.0 if cons == 1 else 0.0)
                    best = (sort_key,
                            self._Match(entry[0], 0, removed, chars, entry[3],
                                        q, cand, text))

        # 1b) Leading-Đ repair (only for alphabetic starts, and target bare name MUST start with Đ/đ)
        repair_best = None
        for cand, removed, chars, raw, is_weak in ordered:
            if is_weak:
                continue
            toks = [t for _, _, t in self._tokenize(cand)]
            if not toks:
                continue
            first = toks[0]
            if not first or not first[0].isalpha() or first.isdigit():
                continue
            if first.startswith(("Đ", "đ")):
                continue
            first_low = first.casefold()
            if first_low in self._STREET_TYPE_WORDS or first_low in ("số", "so"):
                continue
            repaired = "Đ" + cand
            repair_raw = "Đ" + raw if raw else repaired
            key = self._key(repaired)
            ids = index.exact(key)
            if not ids:
                continue
            acc = self._acc(repaired)
            rraw_cf = repair_raw.strip().casefold()
            rraw_nospace = "".join(repair_raw.split()).casefold()
            for idx in ids:
                entry = index.entries[idx]
                if not entry[6].startswith(("Đ", "đ")):
                    continue
                entry_cf, entry_nospace = entry_meta[idx]
                mismatch = self._prefix_mismatch(repaired, entry[0], role)
                type_penalty = self._role_type_penalty(text, role, entry[0])
                cons = consistency_of(entry[0])
                cons_rank = -cons
                raw_exact = 0 if rraw_cf == entry_cf else 1
                raw_nospace = 0 if rraw_nospace == entry_nospace else 1
                sim = self._accent_sim(acc, entry[2])
                sort_key = (0, mismatch, type_penalty, cons_rank, 0,
                            raw_exact, raw_nospace, -sim, removed, chars, 1,
                            1 if entry[3] else 0, -len(key), idx)
                if repair_best is None or sort_key < repair_best[0]:
                    q = 99.0 + bonus - 0.01 * removed + (2.0 if cons == 1 else 0.0)
                    repair_best = (sort_key,
                                   self._Match(entry[0], 1, removed, chars,
                                               entry[3], q, cand, text))
        if repair_best is not None and (best is None or repair_best[0] < best[0]):
            best = repair_best
        if best is not None:
            return best[1]

        # 1c) O(1) secondary exact fallbacks: leading-zero, Telex, collapsed repeats, ambiguous ĐN
        for cand, removed, chars, raw, is_weak in ordered:
            key = self._key(cand)
            if not key:
                continue
            # Leading-zero normalized exact ("Số 08" -> "Số 8", "ĐX-49" -> "ĐX - 049")
            nk = self._num_key(key)
            if nk:
                ids = index.num_key_ids.get(nk)
                if ids:
                    idx = ids[0]
                    entry = index.entries[idx]
                    cons = consistency_of(entry[0])
                    if len(ids) > 1 and (hint_province or hint_ward):
                        for i2 in ids:
                            if consistency_of(index.entries[i2][0]) == 1:
                                idx = i2
                                entry = index.entries[i2]
                                cons = 1
                                break
                    q = 98.5 + bonus - 0.01 * removed + (2.0 if cons == 1 else 0.0)
                    return self._Match(entry[0], 0, removed, chars, entry[3], q, cand, text)

            # Ambiguous province alias ("ĐN" / "TP.ĐN" / "T.ĐN")
            if role == "province" and key in index.ambiguous_aliases and hint_ward:
                amb_ids = index.ambiguous_aliases[key]
                matches_cons = [i for i in amb_ids
                                if self._ward_prov_consistency(hint_ward, index.entries[i][0], hint_ward_raw) == 1]
                if len(matches_cons) == 1:
                    entry = index.entries[matches_cons[0]]
                    return self._Match(entry[0], 0, removed, chars, True,
                                       98.5 + bonus - 0.01 * removed, cand, text)

            if is_weak:
                continue

            # Telex exact ("Yeen Phuj" -> "Yên Phụ", "Taay Hoo" -> "Tây Hồ")
            tkey = self._telex_key(cand)
            if tkey and tkey != key:
                ids = index.exact(tkey)
                if ids:
                    best_t = None
                    for idx in ids:
                        entry = index.entries[idx]
                        cons = consistency_of(entry[0])
                        tp = self._role_type_penalty(text, role, entry[0])
                        sk = (tp, -cons, 1 if entry[3] else 0, idx)
                        if best_t is None or sk < best_t[0]:
                            best_t = (sk, entry, cons)
                    entry, cons = best_t[1], best_t[2]
                    q = 97.5 + bonus - 0.01 * removed + (2.0 if cons == 1 else 0.0)
                    return self._Match(entry[0], 0, removed, chars, entry[3], q, cand, text)

            # Collapsed repeated letters ("Chánhh" -> "Chánh")
            if len(key) >= 5:
                dk = self._dedup_key(key)
                if dk:
                    ids = index.dedup_key_ids.get(dk)
                    if ids:
                        peq = self._make_peq(key)
                        best_d = None
                        for idx in ids:
                            entry = index.entries[idx]
                            bk = entry[4]
                            d = self._osa_bitpar(peq, len(key), bk)
                            if d <= 2:
                                cons = consistency_of(entry[0])
                                tp = self._role_type_penalty(text, role, entry[0])
                                sk = (d, tp, -cons, idx)
                                if best_d is None or sk < best_d[0]:
                                    best_d = (sk, entry, d, cons)
                        if best_d is not None:
                            entry, d, cons = best_d[1], best_d[2], best_d[3]
                            q = 96.0 + bonus - 2.0 * d - 0.01 * removed + (2.0 if cons == 1 else 0.0)
                            return self._Match(entry[0], d, removed, chars, entry[3], q, cand, text)
        return None

    def _match_initialism(self, ordered, text, role, bonus, hint_province=None,
                          high_conf=True):
        index = self._index[role]

        def resolve_ids(ids):
            if not ids:
                return None
            if len(ids) == 1:
                return ids[0]
            if role == "ward" and hint_province:
                cons = [i for i in ids
                        if self._ward_prov_consistency(index.entries[i][0], hint_province, text) == 1]
                if len(cons) == 1:
                    return cons[0]
            return None

        base_q = 95.0 if high_conf else 40.0
        for cand, removed, chars, raw, is_weak in ordered:
            if is_weak:
                continue
            if high_conf:
                if not self._is_abbrev_input(cand):
                    continue
            else:
                ctoks = [t for _, _, t in self._tokenize(cand) if any(c.isalpha() for c in t)]
                if not (len(ctoks) == 1 or (ctoks and all(len(t) == 1 for t in ctoks))):
                    continue
            idx = resolve_ids(index.initial_matches(cand))
            if idx is not None:
                entry = index.entries[idx]
                return self._Match(entry[0], 0, removed, chars, entry[3],
                                   base_q + bonus - 0.01 * removed, cand, text)
        for cand, removed, chars, raw, is_weak in ordered:
            if is_weak or (high_conf and self._is_abbrev_input(cand)):
                continue
            idx = resolve_ids(index.reverse_initial_matches(cand))
            if idx is not None:
                entry = index.entries[idx]
                return self._Match(entry[0], 0, removed, chars, entry[3],
                                   base_q + bonus - 0.01 * removed, cand, text)
        return None

    def _match_segment(self, text, role, fuzzy_budget=None, use_fuzzy=True,
                       hint_province=None, hint_ward=None, hint_ward_raw=""):
        if self._outer_out_of_time():
            return None
        if not text:
            return None
        if self._looks_district(text):
            return None
        if role == "ward" and self._looks_city_admin(text):
            return None
        if role == "province":
            first = next((t for _, _, t in self._tokenize(text)
                          if any(c.isalpha() for c in t)), "")
            if first.casefold() in ("tĩnh", "tịnh"):
                return None

        index = self._index[role]
        cands = self._candidates(text, role)
        if not cands:
            return None
        ordered = sorted(cands, key=lambda x: (1 if x[4] else 0, x[1], x[2], -len(x[0])))
        bonus = self._role_prefix_bonus(text, role)

        # Steps 1, 1b, 1c: NEVER blocked by timeout
        m = self._pick_exact_or_special(cands, ordered, text, role, bonus,
                                        hint_province, hint_ward, hint_ward_raw)
        if m is not None:
            return m

        # Step 1d: Leading junk drop for street & ward (works for ALL n)
        if role in ("street", "ward"):
            raw_toks = self._tokenize(text)
            toks = [t for _, _, t in raw_toks]
            if len(toks) >= 2:
                # Try starting at a clear internal role marker first
                marker_starts = []
                for i in range(1, len(toks)):
                    if role == "street" and self._is_street_marker_tok(toks, i):
                        marker_starts.append(i)
                    elif role == "ward" and self._is_ward_marker_tok(toks, i):
                        marker_starts.append(i)
                for a in marker_starts:
                    sub = text[raw_toks[a][0]:]
                    sub_cands = self._candidates(sub, role)
                    sub_ord = sorted(sub_cands, key=lambda x: (1 if x[4] else 0, x[1], x[2], -len(x[0])))
                    sm = self._pick_exact_or_special(sub_cands, sub_ord, sub, role,
                                                     self._role_prefix_bonus(sub, role),
                                                     hint_province, hint_ward, hint_ward_raw)
                    if sm is not None:
                        sm.removed += a
                        sm.quality = max(85.0, sm.quality - 0.05 * a)
                        sm.raw_seg = text
                        return sm
                # Try dropping 1..8 leading junk tokens (require len(key) >= 4 or preceded by role word)
                for a in range(1, min(len(toks), 9)):
                    sub = text[raw_toks[a][0]:]
                    sub_cands = self._candidates(sub, role)
                    sub_ord = sorted(sub_cands, key=lambda x: (1 if x[4] else 0, x[1], x[2], -len(x[0])))
                    sm = self._pick_exact_or_special(sub_cands, sub_ord, sub, role,
                                                     self._role_prefix_bonus(sub, role),
                                                     hint_province, hint_ward, hint_ward_raw)
                    if sm is not None and sm.quality >= 90.0:
                        matched_key = self._key(sm.text)
                        prev_low = toks[a - 1].casefold()
                        has_kw = (prev_low in self._STRICT_STREET_TYPE_WORDS
                                  if role == "street"
                                  else prev_low in self._WARD_TYPE_WORDS)
                        if len(matched_key) >= 4 or has_kw:
                            sm.removed += a
                            sm.quality = max(85.0, sm.quality - 0.05 * a)
                            sm.raw_seg = text
                            return sm

        # Step 2: High-confidence initialism for ALL 3 roles
        m = self._match_initialism(ordered, text, role, bonus, hint_province, True)
        if m is not None:
            return m

        # Step 3: Bare-only fuzzy search (most-stripped candidates FIRST!)
        if use_fuzzy and not self._out_of_time():
            max_len_allowed = index._max_bare_len + 3
            fuzzy_order = sorted(
                cands,
                key=lambda x: (-x[1], -x[2], len(x[0])),
            )
            seen_keys = set()
            # Also include internal marker-trimmed candidates if street/ward
            fuzzy_pool = list(fuzzy_order)
            if role in ("street", "ward"):
                raw_toks = self._tokenize(text)
                toks = [t for _, _, t in raw_toks]
                for i in range(1, len(toks)):
                    if ((role == "street" and self._is_street_marker_tok(toks, i))
                            or (role == "ward" and self._is_ward_marker_tok(toks, i))):
                        sub = text[raw_toks[i][0]:]
                        sub_cands = self._candidates(sub, role)
                        sub_cands.sort(key=lambda x: (-x[1], -x[2], len(x[0])))
                        for sc in sub_cands:
                            fuzzy_pool.insert(0, (sc[0], sc[1] + i, sc[2], sc[3], sc[4]))
                        break

            # Pre-check hint_ward provinces for province fuzzy hallucination guard
            hint_ward_has_known_prov = False
            if role == "province" and hint_ward:
                hw_provs = self._lookup_ward_provinces(hint_ward, hint_ward_raw)
                hint_ward_has_known_prov = any(
                    p in self._province_label_by_short for p in hw_provs
                )

            _skip_fuzzy_pref = {
                "đường", "duong", "phố", "pho", "phường", "phuong",
                "xã", "xa", "tỉnh", "tinh", "thành", "thanh",
                "tp", "t", "p", "x", "f", "tt",
            }
            best = None
            for cand, removed, chars, raw, is_weak in fuzzy_pool:
                if is_weak:
                    continue
                if role == "street" and best is not None and best[0][0] == 1:
                    break
                # Skip unstripped digit/type-prefix candidates when a stripped bare candidate exists
                if seen_keys or any(c[1] > removed for c in fuzzy_pool):
                    ct0 = cand.split(" ", 1)[0] if cand else ""
                    if ct0.isdigit() or ct0.casefold() in _skip_fuzzy_pref:
                        continue
                key = self._key(cand)
                if not key or key in seen_keys or len(key) > max_len_allowed:
                    continue
                seen_keys.add(key)
                k = self._max_dist(len(key), role)
                if k <= 0:
                    continue
                if role == "street" and k > 2:
                    k = 2
                if role == "street" and fuzzy_budget is not None:
                    if fuzzy_budget[0] <= 0:
                        break
                    fuzzy_budget[0] -= 1
                if self._out_of_time():
                    break
                res = index.search(key, k, self._deadline)
                if not res:
                    continue
                acc = self._acc(cand)
                key_is_known_ward = (role == "ward" and key in self._known_admin_ward_keys)
                for idx, dist in res:
                    entry = index.entries[idx]
                    # Hallucination guards on fuzzy matches
                    if key_is_known_ward:
                        if not hint_province or self._ward_prov_consistency(entry[0], hint_province, text) != 1:
                            continue
                    cons = 0
                    if role == "province" and hint_ward:
                        cons = self._ward_prov_consistency(hint_ward, entry[0], hint_ward_raw)
                        if cons == -1 and hint_ward_has_known_prov:
                            continue
                    elif role == "ward" and hint_province:
                        cons = self._ward_prov_consistency(entry[0], hint_province, text)

                    mismatch = self._prefix_mismatch(cand, entry[0], role)
                    type_penalty = self._role_type_penalty(text, role, entry[0])
                    sim = self._accent_sim(acc, entry[5])
                    sort_key = (dist, mismatch, type_penalty, -cons, removed, chars,
                                1 if entry[3] else 0, -sim, -len(key), idx)
                    if best is None or sort_key < best[0]:
                        q = 90.0 + bonus - 10.0 * dist - 0.01 * removed + (3.0 if cons == 1 else 0.0)
                        best = (sort_key,
                                self._Match(entry[0], dist, removed, chars,
                                            entry[3], q, cand, text))
            if best is not None:
                return best[1]

        # Step 4: last-resort initialism fallback (e.g. lowercase abbreviation)
        return self._match_initialism(ordered, text, role, bonus, hint_province, False)

    # ------------------------------------------------------------ segmentation
    @staticmethod
    def _split_segments(text):
        if "," not in text and ";" not in text:
            s = text.strip()
            return [s] if s else []
        parts = [p.strip() for p in Solution._RE_SPLIT.split(text)]
        return [p for p in parts if p]

    def _looks_province(self, text):
        toks = [t for _, _, t in self._tokenize(text)]
        if not toks:
            return False
        if self._is_prov_marker_tok(toks, 0):
            return True
        k = self._key(text)
        return bool(self._index["province"].exact(k) or k in self._index["province"].ambiguous_aliases)

    def _looks_street(self, text):
        toks = [t for _, _, t in self._tokenize(text)]
        if not toks:
            return False
        if any(c.isdigit() for c in toks[0]):
            return True
        if toks[0].casefold() in self._STRICT_STREET_TYPE_WORDS:
            return True
        return bool(self._index["street"].exact(self._key(text)))

    def _quality(self, roles, matches):
        by_role = dict(zip(roles, matches))
        total = 0.0
        for role in self._ROLES:
            m = by_role.get(role)
            if m is None:
                total -= 1000.0
            else:
                total += m.quality - (1.0 if m.is_alias else 0.0)
        wm = by_role.get("ward")
        pm = by_role.get("province")
        if wm is not None and pm is not None:
            cons = self._ward_prov_consistency(wm.name, pm.name, wm.raw_seg)
            if cons == 1:
                total += 15.0
            elif cons == -1 and (wm.dist > 0 or pm.dist > 0):
                total -= 10.0
        seq = "".join({"street": "S", "ward": "W", "province": "P"}[role]
                      for role, m in zip(roles, matches) if m is not None)
        if seq == "SWP":
            total += 5.0
        elif seq == "PWS":
            total += 1.0
        elif seq in ("SW", "SP", "WP", "S", "W", "P"):
            total += 2.0
        return total

    @staticmethod
    def _permutations(roles):
        if len(roles) == 1:
            return [(roles[0],)]
        if len(roles) == 2:
            return [(roles[0], roles[1]), (roles[1], roles[0])]
        return [(roles[0], roles[1], roles[2]),
                (roles[0], roles[2], roles[1]),
                (roles[1], roles[0], roles[2]),
                (roles[1], roles[2], roles[0]),
                (roles[2], roles[0], roles[1]),
                (roles[2], roles[1], roles[0])]

    @staticmethod
    def _is_reliable(m):
        return m is not None and (m.dist == 0 or m.quality >= 98.0)

    def _resolve_triple(self, s_text, w_text, p_text, match_seg):
        """Province-first triple match with ward/province feedback."""
        pm = match_seg(p_text, "province") if p_text else None
        hp = pm.name if pm is not None else None
        wm = match_seg(w_text, "ward", hint_province=hp) if w_text else None
        hw = wm.name if wm is not None else None
        # Re-match province with ward hint if province was None (e.g. "ĐN")
        # or if fuzzy province contradicts exact ward
        if p_text and hw:
            if pm is None:
                pm = match_seg(p_text, "province", hint_ward=hw, hint_ward_raw=w_text)
            elif pm.dist > 0 and wm.dist == 0:
                if self._ward_prov_consistency(hw, pm.name, w_text) == -1:
                    pm = match_seg(p_text, "province", hint_ward=hw, hint_ward_raw=w_text)
        sm = match_seg(s_text, "street") if s_text else None
        return sm, wm, pm

    def _marker_triples(self, text):
        if self._outer_out_of_time():
            return []
        raw_toks = self._tokenize(text)
        toks = [t for _, _, t in raw_toks]
        if not toks:
            return []
        district_starts = self._district_group_starts(toks)
        city_starts = [i for i in range(len(toks)) if self._is_city_marker(toks, i)]
        ward_markers = [i for i in range(len(toks)) if self._is_ward_marker_tok(toks, i)]
        prov_markers = [i for i in range(len(toks)) if self._is_prov_marker_tok(toks, i)]

        if ward_markers:
            prov_keys = self._index["province"].key_ids
            prov_amb = self._index["province"].ambiguous_aliases
            for i in range(1, len(toks)):
                if i in prov_markers:
                    continue
                k = self._key(" ".join(toks[i:]))
                if k in prov_keys or k in prov_amb:
                    prov_markers.append(i)
            # Also try fuzzy province suffix if no marker landed after the first ward
            last_w = ward_markers[0]
            if not any(pi > last_w for pi in prov_markers):
                n = len(toks)
                for i in range(max(last_w + 1, n - 5), n):
                    sub = text[raw_toks[i][0]:]
                    m = self._match_segment(sub, "province")
                    if m is not None and m.quality >= 75.0:
                        prov_markers.append(i)
                        break

        out = []
        for wi in ward_markers:
            if self._outer_out_of_time():
                break
            for pi in prov_markers:
                if self._outer_out_of_time():
                    return out
                if pi <= wi:
                    continue
                district_end = ([d for d in district_starts if wi < d < pi]
                                + [c for c in city_starts if wi < c < pi])
                ward_end = min(district_end) if district_end else pi
                if ward_end <= wi:
                    continue
                street = (text[raw_toks[0][0]:raw_toks[wi][0]].strip(" ,;/-")
                          if wi > 0 else "")
                ward = text[raw_toks[wi][0]:raw_toks[ward_end][0]].strip(" ,;/-")
                prov = text[raw_toks[pi][0]:].strip(" ,;/-")
                if prov:
                    out.append((street, ward, prov))
        return out

    def _split_two_fields(self, seg_text, role1, role2, match_seg, hint_province=None):
        if self._outer_out_of_time():
            return None
        raw_toks = self._tokenize(seg_text)
        toks = [t for _, _, t in raw_toks]
        n = len(toks)
        if n < 2:
            return None
        d_cuts = (self._district_group_starts(toks)
                  + [i for i in range(n) if self._is_city_marker(toks, i)])

        def eval_split(use_fuzzy):
            best = None
            for i in range(1, n):
                if self._outer_out_of_time():
                    break
                p2 = seg_text[raw_toks[i][0]:].strip(" ,;/-")
                if role2 == "province":
                    m2 = match_seg(p2, role2, use_fuzzy=use_fuzzy)
                elif role2 == "ward":
                    m2 = match_seg(p2, role2, use_fuzzy=use_fuzzy,
                                   hint_province=hint_province)
                else:
                    m2 = match_seg(p2, role2, use_fuzzy=use_fuzzy)
                if m2 is None:
                    continue
                # Check direct end or district cut before i
                end1_opts = [i]
                if role1 in ("ward", "street"):
                    for d in d_cuts:
                        if 0 < d < i:
                            end1_opts.append(d)
                for end1 in end1_opts:
                    p1 = seg_text[:raw_toks[end1 - 1][1]].strip(" ,;/-")
                    if role1 == "ward":
                        hp = m2.name if role2 == "province" else hint_province
                        m1 = match_seg(p1, role1, use_fuzzy=use_fuzzy,
                                       hint_province=hp)
                    elif role1 == "province":
                        m1 = match_seg(p1, role1, use_fuzzy=use_fuzzy)
                    else:
                        m1 = match_seg(p1, role1, use_fuzzy=use_fuzzy)
                    if m1 is None:
                        continue
                    q = m1.quality + m2.quality
                    if role1 == "ward" and role2 == "province":
                        cons = self._ward_prov_consistency(m1.name, m2.name, p1)
                        q += 15.0 if cons == 1 else (-10.0 if cons == -1 and (m1.dist > 0 or m2.dist > 0) else 0.0)
                    elif role1 == "province" and role2 == "ward":
                        cons = self._ward_prov_consistency(m2.name, m1.name, p2)
                        q += 15.0 if cons == 1 else (-10.0 if cons == -1 and (m1.dist > 0 or m2.dist > 0) else 0.0)
                    if role2 == "ward" and role1 == "street" and hint_province:
                        cons = self._ward_prov_consistency(m2.name, hint_province, p2)
                        q += 15.0 if cons == 1 else (-10.0 if cons == -1 and m2.dist > 0 else 0.0)
                    # Mild preference for longer role2 exact match to avoid splitting "Tỉnh Ninh Bình"
                    if m2.dist == 0:
                        q += 0.02 * (n - i)
                    if best is None or q > best[0]:
                        best = (q, m1, m2, p1, p2)
            return best

        res = eval_split(False)
        if res is not None:
            return res[1:]
        res = eval_split(True)
        return res[1:] if res is not None else None

    def _suffix_parse(self, text, matcher=None):
        raw_toks = self._tokenize(text)
        toks = [t for _, _, t in raw_toks]
        n = len(toks)
        if self._outer_out_of_time():
            return None, None, 0, ""
        if n == 0:
            return None, None, 0, ""

        def match(a, b, role, use_fuzzy=True, hint_province=None):
            if a >= b:
                return None
            text_part = text[raw_toks[a][0]:raw_toks[b - 1][1]]
            if matcher is not None:
                return matcher(text_part, role, use_fuzzy=use_fuzzy,
                               hint_province=hint_province)
            return self._match_segment(text_part, role, use_fuzzy=use_fuzzy,
                                       hint_province=hint_province)

        # Collect top province suffix candidates (look back up to 7 tokens)
        prov_candidates = {}
        scored_provs = []
        for i in range(max(0, n - 7), n):
            m = match(i, n, "province")
            if m is None:
                continue
            prov_candidates[i] = m
            key = (0 if m.quality >= 60.0 else 1, m.dist, i)
            scored_provs.append((key, i, m))
        scored_provs.sort(key=lambda x: x[0])

        prov_options = [(i, m) for _, i, m in scored_provs[:3]]
        if not prov_options:
            prov_options.append((n, None))
        else:
            best_ps, best_pm = prov_options[0]
            # "Tuệ Tĩnh Sơn La" boundary check
            if best_pm is not None and best_pm.removed > 0:
                label_end = best_ps + best_pm.removed
                if label_end <= n and label_end in prov_candidates:
                    if all(self._token_removable(toks[k], toks[k:], False, "province")
                           for k in range(best_ps, label_end)):
                        ward_ends = any(
                            (lambda wm: wm is not None
                             and self._acc(wm.text) == self._acc(wm.name))(
                                match(j, label_end, "ward", False))
                            for j in range(max(0, label_end - 6), label_end))
                        if ward_ends:
                            prov_options.insert(0, (label_end, prov_candidates[label_end]))
            # Also try omitting province when a ward marker immediately precedes
            # (fixes "123 Đường Lê Khôi Phường Lào Cai") or when prov_match is fuzzy/stripped
            need_no_prov = (
                best_pm.dist > 0
                or best_pm.removed > 0
                or (best_ps > 0 and self._is_ward_marker_tok(toks, best_ps - 1))
                or (best_ps > 1 and toks[best_ps - 2].casefold() in ("thị", "thi", "đặc", "dac"))
            )
            if need_no_prov:
                prov_options.append((n, None))

        def parse_for_prov(prov_start, prov_match):
            base_prefix_end = prov_start if prov_match is not None else n
            hp = prov_match.name if prov_match is not None else None
            full_cuts = (self._district_group_starts(toks, 0, base_prefix_end)
                         + [i for i in range(base_prefix_end)
                            if self._is_city_marker(toks, i)])
            abbrev_cuts = [i for i in range(base_prefix_end)
                           if self._is_abbrev_district_marker(toks, i)]
            prefix_ends = []
            if full_cuts:
                prefix_ends.append(max(full_cuts))
            if abbrev_cuts:
                prefix_ends.append(max(abbrev_cuts))
            prefix_ends.append(base_prefix_end)
            prefix_ends = list(dict.fromkeys(prefix_ends))

            overall = None
            for prefix_end in prefix_ends:
                if self._outer_out_of_time():
                    break
                best = None
                best_result = None
                best_reliable = 0
                best_wraw = ""

                def consider(street_match, ward_match, pm):
                    nonlocal best, best_result, best_reliable, best_wraw
                    if street_match is None and ward_match is None and pm is None:
                        return
                    matches = [street_match, ward_match, pm]
                    q = self._quality(self._ROLES, matches)
                    if best is None or q > best:
                        best = q
                        best_reliable = sum(1 for m in matches if self._is_reliable(m))
                        best_wraw = ward_match.raw_seg if ward_match else ""
                        best_result = {
                            "street": street_match.name if street_match else None,
                            "ward": ward_match.name if ward_match else None,
                            "province": pm.name if pm else None,
                        }

                ward_candidates = []
                ward_marker = any(self._is_ward_marker_tok(toks, ti)
                                  for ti in range(prefix_end))
                starts_house = bool(toks) and (
                    any(c.isdigit() for c in toks[0])
                    or (len(toks[0]) == 1 and toks[0].isalpha() and toks[0].isupper()))

                def ward_ok(j, wm):
                    if wm.dist <= 0 or ward_marker or not starts_house:
                        return True
                    house_prefix = all(
                        any(c.isdigit() for c in t)
                        or (len(t) == 1 and t.isalpha() and t.isupper())
                        for t in toks[:j])
                    return not (j == 0 or house_prefix)

                # Look back up to 9 tokens for long ward names ("Phường Văn Miếu - Quốc Tử Giám")
                for j in range(max(0, prefix_end - 9), prefix_end):
                    wm = match(j, prefix_end, "ward", False, hint_province=hp)
                    if wm is not None and ward_ok(j, wm):
                        ward_candidates.append((j, wm))
                if not ward_candidates:
                    for j in range(max(0, prefix_end - 9), prefix_end):
                        wm = match(j, prefix_end, "ward", True, hint_province=hp)
                        if wm is not None and ward_ok(j, wm):
                            ward_candidates.append((j, wm))

                if ward_candidates and ward_candidates[0][0] == 0:
                    wm0 = ward_candidates[0][1]
                    pure_ward = (
                        wm0.removed == 0
                        or self._is_ward_marker_tok(toks, 0)
                    )
                    consider(None, wm0, prov_match)
                    if pure_ward:
                        if (overall is None or (best, best_reliable) > (overall[1], overall[2])):
                            overall = (best_result, best, best_reliable, best_wraw)
                        continue

                for j, wm in sorted(ward_candidates):
                    if j <= 0:
                        continue
                    sm = match(0, j, "street")
                    if sm is None:
                        for a in range(1, min(j, 9)):
                            cm = match(a, j, "street", False)
                            if cm is not None and cm.quality >= 90.0:
                                sm = cm
                                break
                    if sm is not None:
                        consider(sm, wm, prov_match)

                if prefix_end > 0:
                    sm = match(0, prefix_end, "street")
                    if sm is None:
                        for a in range(1, min(prefix_end, 9)):
                            cm = match(a, prefix_end, "street", False)
                            if cm is not None and cm.quality >= 90.0:
                                sm = cm
                                break
                    if sm is not None:
                        consider(sm, None, prov_match)

                if best_result is None and prov_match is not None:
                    consider(None, None, prov_match)
                if best_result is not None:
                    if overall is None or (best, best_reliable) > (overall[1], overall[2]):
                        overall = (best_result, best, best_reliable, best_wraw)
                    if (best_result["street"] is not None
                            and best_result["ward"] is not None
                            and best_result["province"] is not None
                            and best_reliable >= 2):
                        break
            return overall

        best_overall = None
        seen_ps = set()
        for ps, pm in prov_options:
            pkey = (ps, pm.name if pm else None)
            if pkey in seen_ps:
                continue
            seen_ps.add(pkey)
            if (self._out_of_time() or self._outer_out_of_time()) and best_overall is not None:
                break
            cand = parse_for_prov(ps, pm)
            if cand is None:
                continue
            if best_overall is None or (cand[1], cand[2]) > (best_overall[1], best_overall[2]):
                best_overall = cand
        return best_overall if best_overall is not None else (None, None, 0, "")

    def _prefix_parse(self, text, matcher=None):
        """Reversed comma-less parse: Province Ward Street."""
        if self._outer_out_of_time():
            return None, None, 0, ""
        raw_toks = self._tokenize(text)
        n = len(raw_toks)
        if n < 2:
            return None, None, 0, ""

        def match(a, b, role, use_fuzzy=True, hint_province=None):
            if a >= b:
                return None
            part = text[raw_toks[a][0]:raw_toks[b - 1][1]]
            if matcher is not None:
                return matcher(part, role, use_fuzzy=use_fuzzy,
                               hint_province=hint_province)
            return self._match_segment(part, role, use_fuzzy=use_fuzzy,
                                       hint_province=hint_province)

        best = None
        for p_end in range(1, min(n, 7)):
            if self._outer_out_of_time():
                break
            pm = match(0, p_end, "province", False)
            if pm is None:
                continue
            for w_end in range(p_end + 1, min(n, p_end + 9) + 1):
                if self._outer_out_of_time():
                    break
                wm = match(p_end, w_end, "ward", False, hint_province=pm.name)
                if wm is None:
                    continue
                sm = match(w_end, n, "street", True) if w_end < n else None
                matches = [pm, wm, sm]
                q = self._quality(("province", "ward", "street"), matches)
                rel = sum(1 for m in matches if self._is_reliable(m))
                res = {
                    "street": sm.name if sm else None,
                    "ward": wm.name if wm else None,
                    "province": pm.name if pm else None,
                }
                if best is None or (q, rel) > (best[1], best[2]):
                    best = (res, q, rel, wm.raw_seg)
        return best if best is not None else (None, None, 0, "")

    def _solve_segments(self, text, segments, joiner=" "):
        if self._outer_out_of_time():
            return {r: self._default[r] for r in self._ROLES}, -1e9, 0, ""
        if not segments:
            return {r: self._default[r] for r in self._ROLES}, -1e9, 0, ""
        n = len(segments)
        match_cache = {}
        fuzzy_budget = [self._STREET_FUZZY_BUDGET]

        def match_seg(seg_text, role, use_fuzzy=True, hint_province=None,
                      hint_ward=None, hint_ward_raw=""):
            key = (seg_text, role, use_fuzzy, hint_province, hint_ward, hint_ward_raw)
            if key not in match_cache:
                if self._outer_out_of_time():
                    return None
                if use_fuzzy:
                    cached_exact = match_cache.get(
                        (seg_text, role, False, hint_province, hint_ward, hint_ward_raw)
                    )
                    if cached_exact is not None:
                        match_cache[key] = cached_exact
                        return cached_exact
                match_cache[key] = self._match_segment(
                    seg_text, role, fuzzy_budget, use_fuzzy,
                    hint_province, hint_ward, hint_ward_raw,
                )
            return match_cache[key]

        best = None
        best_result = None
        best_reliable = 0
        best_wraw = ""

        def consider_matches(roles, matches):
            nonlocal best, best_result, best_reliable, best_wraw
            if all(m is None for m in matches):
                return
            q = self._quality(roles, matches)
            rel = sum(1 for m in matches if self._is_reliable(m))
            if best is None or (q, rel) > (best, best_reliable):
                best = q
                best_reliable = rel
                out = {r: self._default[r] for r in self._ROLES}
                wraw = ""
                for r, m in zip(roles, matches):
                    if m is not None:
                        out[r] = m.name
                        if r == "ward":
                            wraw = m.raw_seg
                best_result = out
                best_wraw = wraw

        def consider(groups, roles):
            if len(groups) != len(roles):
                return
            # Province -> Ward (with hint_province) -> Street
            by_role_text = dict(zip(roles, groups))
            p_t = by_role_text.get("province")
            w_t = by_role_text.get("ward")
            s_t = by_role_text.get("street")
            sm, wm, pm = self._resolve_triple(s_t, w_t, p_t, match_seg)
            m_map = {"street": sm, "ward": wm, "province": pm}
            consider_matches(roles, [m_map[r] for r in roles])

        if n == 3:
            sm, wm, pm = self._resolve_triple(segments[0], segments[1], segments[2], match_seg)
            consider_matches(self._ROLES, [sm, wm, pm])
            # Fast path: all 3 reliable
            if all(self._is_reliable(m) for m in (sm, wm, pm)):
                return best_result, best, best_reliable, best_wraw
            # Fast path: canonical 3-part with 2 reliable and 1 missing (slide-6 example 2):
            # check swapped roles with exact-only matching (no fuzzy on OOV segment).
            if (sum(self._is_reliable(m) for m in (sm, wm, pm)) == 2
                    and any(m is None for m in (sm, wm, pm))):
                for roles in self._permutations(self._ROLES):
                    if roles == self._ROLES:
                        continue
                    by_r = dict(zip(roles, segments))
                    pm2 = match_seg(by_r["province"], "province", use_fuzzy=False)
                    wm2 = match_seg(by_r["ward"], "ward", use_fuzzy=False,
                                    hint_province=(pm2.name if pm2 else None))
                    sm2 = match_seg(by_r["street"], "street", use_fuzzy=False)
                    m_map2 = {"street": sm2, "ward": wm2, "province": pm2}
                    consider_matches(roles, [m_map2[r] for r in roles])
                return best_result, best, best_reliable, best_wraw
            for roles in self._permutations(self._ROLES):
                if roles == self._ROLES:
                    continue
                consider(segments, roles)
            # Tightly gated merge+split fallbacks
            if best_result is None:
                return {r: self._default[r] for r in self._ROLES}, -1e9, 0, ""
            if any(best_result.get(r) is None for r in self._ROLES):
                if not self._is_reliable(wm) and not self._is_reliable(pm):
                    sp = self._split_two_fields(segments[2], "ward", "province", match_seg)
                    if sp is not None:
                        sm_m = match_seg(joiner.join(segments[:2]), "street")
                        consider_matches(self._ROLES, [sm_m, sp[0], sp[1]])
                if self._is_reliable(pm) and not self._is_reliable(wm):
                    sp = self._split_two_fields(joiner.join(segments[:2]), "street", "ward",
                                                match_seg, hint_province=pm.name)
                    if sp is not None:
                        consider_matches(self._ROLES, [sp[0], sp[1], pm])
                if self._is_reliable(sm) and (not self._is_reliable(wm) or not self._is_reliable(pm)):
                    sp = self._split_two_fields(joiner.join(segments[1:]), "ward", "province",
                                                match_seg)
                    if sp is not None:
                        consider_matches(self._ROLES, [sm, sp[0], sp[1]])
            return best_result, best, best_reliable, best_wraw

        if n == 2:
            # 1) Direct 2-role assignments
            for i in range(3):
                for j in range(3):
                    if i != j:
                        consider(segments, (self._ROLES[i], self._ROLES[j]))
            # 2) Sub-segment splits for 1-missing-comma addresses
            sm_a = match_seg(segments[0], "street")
            if sm_a is not None:
                sp = self._split_two_fields(segments[1], "ward", "province", match_seg)
                if sp is not None:
                    consider_matches(self._ROLES, [sm_a, sp[0], sp[1]])
            pm_b = match_seg(segments[1], "province")
            if pm_b is not None:
                sp = self._split_two_fields(segments[0], "street", "ward", match_seg,
                                            hint_province=pm_b.name)
                if sp is not None:
                    consider_matches(self._ROLES, [sp[0], sp[1], pm_b])
            pm_a = match_seg(segments[0], "province")
            if pm_a is not None:
                sp = self._split_two_fields(segments[1], "ward", "street", match_seg,
                                            hint_province=pm_a.name)
                if sp is not None:
                    consider_matches(("province", "ward", "street"), [pm_a, sp[0], sp[1]])
            # 3) Marker triples across full text
            for groups in self._marker_triples(text):
                consider(groups, self._ROLES)
            return (best_result if best_result is not None
                    else {r: self._default[r] for r in self._ROLES},
                    best if best is not None else -1e9, best_reliable, best_wraw)

        if n == 1:
            markers = self._marker_triples(text)
            for groups in markers:
                consider(groups, self._ROLES)
            if best_result is not None and best_reliable >= 2 and all(best_result.get(r) for r in self._ROLES):
                return best_result, best, best_reliable, best_wraw

            s_res, s_q, s_rel, s_wraw = self._suffix_parse(text, match_seg)
            if s_res is not None and s_rel >= 2 and all(s_res.get(r) for r in self._ROLES):
                if best is None or s_q > best:
                    return s_res, s_q, s_rel, s_wraw
                return best_result, best, best_reliable, best_wraw

            if s_res is not None and (best is None or s_q > best):
                if not (best is not None and s_rel == 0):
                    best_result, best, best_reliable, best_wraw = s_res, s_q, s_rel, s_wraw

            # Reversed comma-less fallback: Province Ward Street
            p_res, p_q, p_rel, p_wraw = self._prefix_parse(text, match_seg)
            if p_res is not None and (best is None or p_q > best):
                best_result, best, best_reliable, best_wraw = p_res, p_q, p_rel, p_wraw

            # Whole-string single-field fallback for short strings
            if not markers and len(self._tokenize(text)) <= 8:
                for role in self._ROLES:
                    consider(segments, (role,))

            if best_result is None:
                return {r: self._default[r] for r in self._ROLES}, -1e9, 0, ""
            return best_result, best, best_reliable, best_wraw

        # n >= 4: O(n) province/ward pre-match + fast canonical/reversed/merge paths
        p_matches = [match_seg(s, "province") for s in segments]
        w_matches = [match_seg(s, "ward") for s in segments]

        # Canonical fast paths
        if not any(self._looks_province(s) for s in segments[3:]):
            sm, wm, pm = self._resolve_triple(segments[0], segments[1], segments[2], match_seg)
            if all(m is not None and m.dist == 0 for m in (sm, wm, pm)):
                return ({"street": sm.name, "ward": wm.name, "province": pm.name},
                        self._quality(self._ROLES, [sm, wm, pm]), 3, wm.raw_seg)
        if not any(self._looks_street(s) for s in segments[:-3]):
            sm, wm, pm = self._resolve_triple(segments[-3], segments[-2], segments[-1], match_seg)
            if all(m is not None and m.dist == 0 for m in (sm, wm, pm)):
                return ({"street": sm.name, "ward": wm.name, "province": pm.name},
                        self._quality(self._ROLES, [sm, wm, pm]), 3, wm.raw_seg)

        # Best canonical (s < w < p) triple guided by pre-matched w/p
        cand_p = [i for i in range(2, n) if p_matches[i] is not None]
        cand_w = [i for i in range(1, n - 1) if w_matches[i] is not None]
        scored_wp = []
        for pi in cand_p:
            pm = p_matches[pi]
            for wi in cand_w:
                if wi >= pi:
                    continue
                wm = w_matches[wi]
                cons = self._ward_prov_consistency(wm.name, pm.name, segments[wi])
                if cons == -1 and (wm.dist > 0 or pm.dist > 0):
                    continue
                sc = pm.quality + wm.quality + (15.0 if cons == 1 else 0.0)
                scored_wp.append((sc, wi, pi))
        scored_wp.sort(reverse=True)

        # Try top (wi, pi) pairs with individual street segment si < wi and merged prefix
        for _, wi, pi in scored_wp[:6]:
            pm = p_matches[pi]
            wm = match_seg(segments[wi], "ward", hint_province=pm.name) or w_matches[wi]
            for si in range(wi):
                sm = match_seg(segments[si], "street")
                if sm is not None:
                    consider_matches(self._ROLES, [sm, wm, pm])
            if wi >= 2:
                sm_merge = match_seg(joiner.join(segments[:wi]), "street")
                if sm_merge is not None:
                    consider_matches(self._ROLES, [sm_merge, wm, pm])
            if best_result is not None and best_reliable == 3 and all(best_result.get(r) for r in self._ROLES):
                if not any(self._looks_province(segments[j]) for j in range(pi + 1, n)):
                    return best_result, best, best_reliable, best_wraw

        # Also consider best single-role matches + adjacent merges for split street/ward/province
        if n <= 6:
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    g = (joiner.join(segments[:i]),
                         joiner.join(segments[i:j]),
                         joiner.join(segments[j:]))
                    consider(g, self._ROLES)
        else:
            # Bounded merges around top w/p positions
            for _, wi, pi in scored_wp[:3]:
                if wi + 1 < pi:
                    consider((joiner.join(segments[:wi]),
                              joiner.join(segments[wi:pi]),
                              joiner.join(segments[pi:])), self._ROLES)

        # Reversed order (p < w < s) if segment 0 matches province
        if p_matches[0] is not None:
            for pi in [i for i in range(0, n - 2) if p_matches[i] is not None][:2]:
                for wi in range(pi + 1, n - 1):
                    if w_matches[wi] is None:
                        continue
                    pm = p_matches[pi]
                    wm = match_seg(segments[wi], "ward", hint_province=pm.name) or w_matches[wi]
                    for si in range(wi + 1, n):
                        sm = match_seg(segments[si], "street")
                        if sm is not None:
                            consider_matches(("province", "ward", "street"), [pm, wm, sm])
                    if n - wi - 1 >= 2:
                        sm_m = match_seg(joiner.join(segments[wi + 1:]), "street")
                        if sm_m is not None:
                            consider_matches(("province", "ward", "street"), [pm, wm, sm_m])

        # Fall back to best single (w, p), (s, p), or (s, w) if triple wasn't found
        if best_result is None or sum(bool(best_result.get(r)) for r in self._ROLES) < 2:
            for pi in range(n - 1, -1, -1):
                if p_matches[pi] is not None:
                    for wi in range(pi - 1, -1, -1):
                        if w_matches[wi] is not None:
                            consider_matches(("ward", "province"), [w_matches[wi], p_matches[pi]])
                            break
                    for si in range(pi):
                        sm = match_seg(segments[si], "street")
                        if sm is not None:
                            consider_matches(("street", "province"), [sm, p_matches[pi]])
                    if best_result is None:
                        consider_matches(("province",), [p_matches[pi]])
                    break
            if best_result is None:
                for wi in range(n - 1, -1, -1):
                    if w_matches[wi] is not None:
                        consider_matches(("ward",), [w_matches[wi]])
                        break

        if best_result is None:
            return {r: self._default[r] for r in self._ROLES}, -1e9, 0, ""
        return best_result, best, best_reliable, best_wraw

    def _solve(self, text):
        if self._outer_out_of_time():
            return {r: self._default[r] for r in self._ROLES}, ""
        segments = self._split_segments(text)
        res, q, rel, wraw = self._solve_segments(text, segments, " ")
        if res is None:
            res = {r: self._default[r] for r in self._ROLES}
            rel = 0
        if self._outer_out_of_time() or (rel == 3 and all(res.get(r) for r in self._ROLES)):
            return res, wraw

        # Alternative delimiters if primary parse wasn't fully reliable
        for pat, joiner in (
            (self._RE_ALT_DELIM_PIPE, " | "),
            (self._RE_ALT_DELIM_DASH, " - "),
            (self._RE_ALT_DELIM_SLASH, " / "),
        ):
            if self._outer_out_of_time():
                break
            if not pat.search(text):
                continue
            parts = [p.strip() for p in pat.split(text) if p.strip()]
            if len(parts) < 2 or len(parts) > 8:
                continue
            r2, q2, rel2, wraw2 = self._solve_segments(text, parts, joiner)
            if (q2, rel2) > (q, rel):
                res, q, rel, wraw = r2, q2, rel2, wraw2
                if rel == 3 and all(res.get(r) for r in self._ROLES):
                    return res, wraw

        # Try converting location parentheticals into commas (e.g. "Phường Cẩm Lệ (Đà Nẵng)")
        if ("(" in text and ")" in text and not self._outer_out_of_time()
                and not (rel == 3 and all(res.get(r) for r in self._ROLES))):
            alt_text = text.replace("(", ", ").replace(")", ", ")
            alt_segs = self._split_segments(alt_text)
            if len(alt_segs) >= 2:
                r2, q2, rel2, wraw2 = self._solve_segments(alt_text, alt_segs, " ")
                if (q2, rel2) > (q, rel):
                    res, q, rel, wraw = r2, q2, rel2, wraw2

        return res, wraw

    # ------------------------------------------------------------ public API
    @staticmethod
    def _clean_extra(text):
        if ("\u200b" in text or "\u200c" in text or "\u200d" in text
                or "\ufeff" in text or "\u00ad" in text):
            text = Solution._RE_ZERO_WIDTH.sub("", text)
        if any(c in text for c in "，；：（）"):
            text = (text.replace("，", ",").replace("；", ";")
                        .replace("：", ":").replace("（", "(").replace("）", ")"))
        if "\n" in text or "\r" in text:
            text = Solution._RE_NEWLINES.sub(", ", text)
        if "\t" in text or "\xa0" in text or "  " in text or any(ord(c) >= 0x2000 for c in text):
            text = Solution._RE_SPACES.sub(" ", text).strip()

        def strip_trailing_phone(s):
            m = Solution._RE_TRAILING_PHONE.search(s)
            if m and Solution._phone_digits_valid(m.group(1)):
                return s[:m.start()].strip(" ,;.")
            return s

        def strip_leading_phone(s):
            m = Solution._RE_LEADING_PHONE.match(s)
            if m and Solution._phone_digits_valid(m.group(1)):
                prefix = s[:m.start(1)]
                if "," not in prefix and ";" not in prefix and m.end() < len(s):
                    return s[m.end():].strip(" ,;")
            return s

        has_phone_hint = ("0" in text or "84" in text)
        for _ in range(3):
            prev = text
            if has_phone_hint:
                text = strip_trailing_phone(text)
            text = Solution._RE_TRAILING_COUNTRY.sub("", text).strip(" ,;.")
            text = Solution._RE_TRAILING_LANDMARK.sub("", text).strip(" ,;.")
            if has_phone_hint:
                text = Solution._RE_TRAILING_PHONE_LABEL.sub("", text).strip(" ,;.")
            if text == prev:
                break

        if text[:1] in "ĐđDdAa":
            text = Solution._RE_LEADING_ADDR_LABEL.sub("", text)
        if has_phone_hint:
            text = strip_leading_phone(text)
        # Re-check trailing dot/punctuation
        text = text.strip(" ,;.")
        return text

    def process(self, s: str):
        if not isinstance(s, str):
            s = "" if s is None else str(s)
        text = unicodedata.normalize("NFC", s).strip()
        if not text:
            return {r: self._default[r] for r in self._ROLES}
        self._outer_deadline = time.perf_counter() + self._OUTER_TIME_BUDGET
        try:
            text = self._clean_extra(text)
            if not text:
                return {r: self._default[r] for r in self._ROLES}
            self._deadline = time.perf_counter() + self._TIME_BUDGET
            try:
                out, wraw = self._solve(text)
            finally:
                self._deadline = None
            out = self._infer_province_from_ward(out, wraw)
            return {
                "province": out.get("province", self._default["province"]),
                "ward": out.get("ward", self._default["ward"]),
                "street": out.get("street", self._default["street"]),
            }
        finally:
            self._outer_deadline = None
