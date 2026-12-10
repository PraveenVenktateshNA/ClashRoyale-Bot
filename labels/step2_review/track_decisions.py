# sheet -> {tile: label}; label = class slug, "x" = not a unit, "?" = unit, unsure
# (frames holding a "?" track are dropped at clean-up). DEFAULT applies to tiles
# not listed: "pred" = keep classifier name, "x" = not a unit.
D = {}
DEFAULT = {}
DEFAULT[0] = "x"; D[0] = {t: "?" for t in (0, 3, 18, 22, 36, 37, 39, 40, 47)}
# note: s00 tiles 27, 29 are zoomed-out end-of-match frames -> exclude those frames
DEFAULT[1] = "x"; D[1] = {12: "?", 33: "?", 36: "mini-pekka", 15: "?", 24: "?", 16: "?"}
# s01 tiles 25, 27-30 zoomed-out / end-of-match frames
DEFAULT[2] = "x"; D[2] = {**{t: "?" for t in (4, 7, 8, 12, 17, 18, 22, 24, 29, 31, 32, 38, 39, 40, 41)}, 16: "archer"}
# s02 tile 34 zoomed-out frame; 42-46 gift-box decorations (x)
DEFAULT[3] = "x"; D[3] = {t: "?" for t in (0, 3, 9, 11, 12, 15, 26, 27, 28, 37, 44, 47)}
# s03 tiles 18-22 end-of-match screens
DEFAULT[4] = "x"; D[4] = {}
# minion sheets: "swarm" = one box over 2-3 minions -> split later or drop frames
DEFAULT[5] = "swarm"; D[5] = {**{t: "minion" for t in (3, 8, 10, 11, 13, 14, 16, 17, 20, 24, 26, 34, 38, 42)},
                              **{t: "?" for t in (18, 19, 23, 39, 47)}}
DEFAULT[6] = "swarm"; D[6] = {**{t: "minion" for t in (4, 5, 6, 10, 11, 12, 13, 14, 22, 27, 30, 32, 34, 40, 46, 47)},
                              **{t: "?" for t in (9, 15, 16, 17, 18, 36, 37, 39, 42, 44)}, 38: "archer"}
DEFAULT[7] = "swarm"; D[7] = {**{t: "minion" for t in (0, 3, 4, 7, 8, 12, 15, 16, 23, 24, 37, 39, 44, 47)},
                              **{t: "?" for t in (1, 5, 6, 9, 10, 11, 13, 17, 20, 25, 27, 28, 31, 33, 35, 36)}}
DEFAULT[8] = "swarm"; D[8] = {**{t: "minion" for t in (0, 3, 4, 6, 8, 12, 13, 14, 16, 20, 21, 28, 31, 34, 36, 37, 38, 40, 43)},
                              **{t: "?" for t in (1, 5, 7, 9, 15, 17, 18, 19, 22, 23, 27, 35, 39, 41, 44)}}
DEFAULT[9] = "giant"; D[9] = {t: "?" for t in (0, 4, 6, 10, 15, 18, 19, 22, 23, 24, 28, 32, 33, 38, 42, 43, 46, 47)}
DEFAULT[10] = "giant"; D[10] = {**{t: "?" for t in (2, 4, 5, 7, 13, 14, 16, 19, 20, 23, 31, 33, 34, 37, 38, 39, 40)}, 11: "x", 12: "x"}
DEFAULT[11] = "x"; D[11] = {**{t: "archer" for t in (0, 1, 5, 25, 32, 34)},
                            **{t: "?" for t in (2, 3, 4, 8, 9, 10, 13, 14, 15, 16, 17, 20, 31, 40, 43, 44)}}
DEFAULT[12] = "x"; D[12] = {**{t: "archer" for t in (11, 33, 39, 42)}, 14: "swarm",
                            **{t: "?" for t in (10, 12, 13, 17, 18, 19, 20, 23, 24, 25, 27, 34, 35, 36, 38, 40, 41, 43, 44)}}
DEFAULT[13] = "x"; D[13] = {**{t: "archer" for t in (28, 29, 31, 33, 36)},
                            **{t: "?" for t in (0, 2, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 27, 32, 34, 35, 37, 38, 39, 43, 44)}}
DEFAULT[14] = "x"; D[14] = {**{t: "?" for t in (0, 2, 4, 9, 10, 11, 12, 13, 14, 15, 16)}, 17: "archer"}
DEFAULT[15] = "knight"; D[15] = {t: "?" for t in (5, 10, 13, 25, 26, 29, 30, 32, 37, 40)}
DEFAULT[16] = "knight"; D[16] = {1: "?", 2: "x", 3: "?"}
DEFAULT[17] = "mini-pekka"; D[17] = {t: "?" for t in (13, 19, 22, 23, 26, 27, 30, 35, 39)}
DEFAULT[18] = "musketeer"; D[18] = {**{t: "?" for t in (0, 2, 3, 4, 6, 7, 10, 11, 16, 21, 22, 26, 27, 31, 32, 36, 37, 39, 41)}, 18: "mini-pekka"}
DEFAULT[19] = "archer"; D[19] = {t: "?" for t in (2, 4, 5, 7, 8, 9, 14, 15, 18, 31, 32, 34, 37, 38)}
DEFAULT[20] = "archer"; D[20] = {t: "?" for t in (1, 5, 6, 13, 15, 17, 23)}
DEFAULT[21] = "x"; D[21] = {1: "?"}
DEFAULT[22] = "mini-pekka"; D[22] = {t: "?" for t in (3, 4, 6, 7, 8, 9)}
DEFAULT[23] = "x"; D[23] = {0: "?", 3: "?", 4: "?", 9: "?", 6: "archer"}
DEFAULT[24] = "x"; D[24] = {0: "?"}
DEFAULT[25] = "Z"; D[25] = {7: "?"}
# "Z" = zoomed-out / end-of-match frame: exclude the whole frame
for s, ts in {0: (27, 29), 1: (25, 27, 28, 29, 30), 2: (34,), 3: (18, 19, 20, 21, 22), 11: (6, 21, 23, 24), 12: (21,)}.items():
    D[s].update({t: "Z" for t in ts})
