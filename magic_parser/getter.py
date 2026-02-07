from pathlib import Path

import numpy as np
import pandas as pd
import pybktree
from rapidfuzz.distance import Levenshtein
from mtgsdk import Card as ClientCard

from magic_parser.clean_str import clean


from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, HttpUrl
from tqdm import tqdm


class Legality(BaseModel):
    format: str
    legality: str


class Ruling(BaseModel):
    date: str
    text: str


class ForeignName(BaseModel):
    name: str
    text: Optional[str] = None
    type: Optional[str] = None
    flavor: Optional[str] = None
    language: str
    multiverseid: Optional[int] = None


class Card(BaseModel):
    name: str
    layout: str
    mana_cost: Optional[str]
    cmc: float
    colors: Optional[List[str]]
    color_identity: Optional[List[str]]
    names: Optional[List[str]]
    type: str
    supertypes: Optional[List[str]]
    subtypes: Optional[List[str]]
    types: List[str]
    rarity: str
    text: Optional[str]
    flavor: Optional[str]
    artist: Optional[str]
    number: Optional[str]
    power: Optional[str]
    toughness: Optional[str]
    loyalty: Optional[str]
    multiverse_id: Optional[int]
    variations: Optional[List[str]]
    watermark: Optional[str]
    border: Optional[str]
    timeshifted: Optional[bool]
    hand: Optional[str]
    life: Optional[str]
    release_date: Optional[str]
    starter: Optional[bool]
    printings: Optional[List[str]]
    original_text: Optional[str]
    original_type: Optional[str]
    source: Optional[str]
    image_url: Optional[HttpUrl]
    set: Optional[str]
    set_name: Optional[str]
    id: str

    legalities: Optional[List[Legality]]
    rulings: Optional[List[Ruling]]
    foreign_names: Optional[List[ForeignName]]

    @classmethod
    def from_card(cls, card: ClientCard):
        return Card(
            name=card.name,
            layout=card.layout,
            mana_cost=card.mana_cost,
            cmc=card.cmc,
            colors=card.colors,
            color_identity=card.color_identity,
            names=card.names,
            type=card.type,
            supertypes=card.supertypes,
            subtypes=card.subtypes,
            types=card.types,
            rarity=card.rarity,
            text=card.text,
            flavor=card.flavor,
            artist=card.artist,
            number=card.number,
            power=card.power,
            toughness=card.toughness,
            loyalty=card.loyalty,
            multiverse_id=card.multiverse_id,
            variations=card.variations,
            watermark=card.watermark,
            border=card.border,
            timeshifted=card.timeshifted,
            hand=card.hand,
            life=card.life,
            release_date=card.release_date,
            starter=card.starter,
            printings=card.printings,
            original_text=card.original_text,
            original_type=card.original_type,
            source=card.source,
            image_url=card.image_url,
            set=card.set,
            set_name=card.set_name,
            id=card.id,
            legalities=[Legality.model_validate(i) for i in (card.legalities or [])],
            rulings=[Ruling.model_validate(i) for i in (card.rulings or [])],
            foreign_names=[
                ForeignName.model_validate(i) for i in (card.foreign_names or [])
            ],
        )


class MagicDictionary:
    """
    Fuzzy Magic: The Gathering card name lookup dictionary.

    This class loads a card name dataset, builds a BK-tree for fuzzy string
    matching, and provides utilities to resolve noisy OCR words to official
    card entries via Levenshtein distance and an external card API.
    """
    def __init__(
        self,
        summary_path: Path | str = (Path(__file__).parent / "summary.csv"),
        weights: tuple[int, int, int] = (2, 2, 1),
        threshold: float = 0.5,
        nb_tries: int = 5,
    ) -> None:
        """
        Initialize the dictionary and build the BK-tree.

        Parameters
        ----------
        summary_path : Path or str
            Path to the CSV summary file containing card metadata.
        weights : tuple[int, int, int]
            Levenshtein weight tuple (insert, delete, substitute).
        threshold : float
            Maximum normalized distance threshold for fuzzy matching.
        nb_tries : int
            Number of threshold steps used during progressive search.
        """
        _df = pd.read_csv(summary_path)
        name = pd.concat([_df["name_fr"], _df["name_en"]]).str.lower()
        df = (
            pd.DataFrame(
                {"mid": pd.concat([_df["mid"], _df["mid"]]), "name": name.apply(clean)}
            )
            .dropna()
            .drop_duplicates()
        )
        self.df = df
        self.threshold = threshold
        self.weights = weights
        self.nb_tries = nb_tries

        self.tree = pybktree.BKTree(self.distance, self.df["name"].unique())

    def distance(self, s1, s2):
        """
        Compute normalized Levenshtein distance between two strings.

        Parameters
        ----------
        s1 : str
            First string.
        s2 : str
            Second string.

        Returns
        -------
        float
            Normalized distance in [0, 1].
        """
        return Levenshtein.normalized_distance(s1, s2, weights=self.weights)

    def get_from_api_with_uncessfull(self, words: list[str]):
        """
        Resolve words to card objects using the external API.

        Words that cannot be matched return None.

        Parameters
        ----------
        words : list[str]
            List of parsed card name strings.

        Returns
        -------
        list[Card | None]
            List of resolved Card objects or None for failed matches.
        """
        out: list[Card | None] = []
        df_words = self.find_name_id(words)
        for mid in tqdm(df_words["mid"]):
            if not mid or pd.isna(mid):
                out.append(None)
                continue
            out.append(Card.from_card(ClientCard.find(int(mid))))
        return out

    def get_from_api(self, words: list[str]):
        """
        Resolve words to card objects, filtering failed matches.

        Parameters
        ----------
        words : list[str]
            List of parsed card name strings.

        Returns
        -------
        list[Card]
            List of successfully resolved Card objects.
        """
        alls = self.get_from_api_with_uncessfull(words)
        out: list[Card] = [i for i in alls if i]
        return out

    def find_name_id(self, words: list[str]):
        """
        Fuzzy-match words to canonical card names and IDs.

        Parameters
        ----------
        words : list[str]
            List of input words.

        Returns
        -------
        pandas.DataFrame
            DataFrame containing parsed words, matched names, scores, and card IDs.
        """
        guessed = [self.query(i) for i in words]
        score = [i[0] if i else None for i in guessed]
        guessed = [i[-1] if i else None for i in guessed]
        df = pd.DataFrame(
            {
                "_idx": list(range(len(words))),
                "parsed": words,
                "name": guessed,
                "score": score,
            }
        )
        return (
            df.merge(self.df, how="left", on="name")
            .groupby("_idx")
            .first()
            .reset_index(drop=True)
        )

    def query(self, word: str):
        """
        Find the best fuzzy match for a word.

        The search progressively increases the allowed distance threshold.

        Parameters
        ----------
        word : str
            Input word.

        Returns
        -------
        tuple or None
            Best match tuple (distance, name) or None if no match found.
            
        """
        if not word:
            return
        best_matches = []
        for i in np.linspace(0, self.threshold, self.nb_tries):
            best_matches.extend(self.query_n(word, float(i)))
            if best_matches:
                return best_matches[0]

    def query_n(self, word: str, n: float):
        """
        Query the BK-tree for matches within a given distance threshold.

        Parameters
        ----------
        word : str
            Input word.
        n : float
            Maximum normalized distance threshold.

        Returns
        -------
        list
            List of matching (distance, word) tuples.
        """
        return self.tree.find(word, n)
