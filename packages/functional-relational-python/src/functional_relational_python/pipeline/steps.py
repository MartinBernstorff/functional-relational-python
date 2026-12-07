"""Steps build frp-ir and check nothing.

A pipeline is itself a step, so user-defined steps compose exactly like built-in
ones.
"""

import functools
from collections.abc import Callable, Iterable
from typing import overload

import pydantic
from pydantic.fields import FieldInfo

from functional_relational_python.entity_graph.entity_graph import (
    EntityNode,
    FieldName,
)
from functional_relational_python.pipeline import ir

type Step = Callable[[ir.Node], ir.Node]


def omit(fields: FieldName | ir.Select) -> Step:
    """Removes the field named `fields`, or every field `fields` selects."""

    def step(node: ir.Node) -> ir.Node:
        return ir.Omit(input=node, fields=fields)

    return step


@overload
def rename(fields: FieldName, new: FieldName) -> Step: ...


@overload
def rename(fields: ir.Select, new: ir.FieldRenaming) -> Step: ...


def rename(fields: FieldName | ir.Select, new: FieldName | ir.FieldRenaming) -> Step:
    """Renames the field named `fields` to `new`.

    With a Select, renames every selected field to `new` of its old name.
    """
    # The overloads keep a Select with a name, and a name with a function, out;
    # this is what they would mean.
    match new:
        case FieldName() as name:

            def renaming(_old: FieldName) -> FieldName:
                return name

        case _:
            renaming = new

    def step(node: ir.Node) -> ir.Node:
        match fields:
            case FieldName():
                return ir.Rename(input=node, field=fields, new=renaming(fields))
            case ir.Select():
                return ir.RenameSelected(input=node, fields=fields, new=renaming)

    return step


def retype(fields: FieldName | ir.Select, transform: ir.TypeTransform) -> Step:
    """Gives the field named `fields`, or every field `fields` selects, the type
    `transform` maps its type to.

    Only a WriteModel may retype. E.g. an update write model widens its fields with
    `retype(select(...), lambda annotation: annotation | MISSING)`, then defaults
    them to `MISSING`.
    """

    def step(node: ir.Node) -> ir.Node:
        return ir.Retype(input=node, fields=fields, transform=transform)

    return step


def retype_to(fields: FieldName | ir.Select, annotation: ir.RuntimeAnnotation) -> Step:
    """Gives the field named `fields`, or every field `fields` selects, the type
    `annotation`."""

    def transform(_old: ir.RuntimeAnnotation) -> ir.RuntimeAnnotation:
        return annotation

    return retype(fields, transform)


def default(fields: FieldName | ir.Select, value: ir.UncheckedDefault) -> Step:
    """Sets the default of the field named `fields`, or of every field `fields`
    selects, in the generated model.

    `value` is a literal: `None`, `MISSING`, a number, a string, a boolean, an
    empty list or dict, or an enum member. A mapping still fills every field from
    the from_model; the default only appears in the model.
    """

    def step(node: ir.Node) -> ir.Node:
        return ir.Default(input=node, fields=fields, value=value)

    return step


@overload
def add(name: FieldName, annotation: ir.AddedType) -> Step: ...


@overload
def add(
    name: FieldName, annotation: ir.AddedType, default: ir.UncheckedDefault
) -> Step: ...


def add(
    name: FieldName,
    annotation: ir.AddedType,
    default: ir.UncheckedDefault = ir.NoDefault,
) -> Step:
    """Declares a new field `name`, typed `annotation`, with no value from the
    from_model, e.g. the literal tag of a tagged union.

    `default` is a literal, as for `default`. A View's added field needs one: its
    mapping leaves the field out, so the model fills it with its default. In a
    WriteModel it is optional.
    """
    # The class stands for "no default given", which the overloads spell out;
    # unlike an instance, it calls nothing in the signature.
    given = ir.NoDefault() if default is ir.NoDefault else default

    def step(node: ir.Node) -> ir.Node:
        return ir.Add(
            input=node,
            name=name,
            info=FieldInfo.from_annotation(annotation),
            default=given,
        )

    return step


def pick(fields: Iterable[ir.FieldName]) -> Step:
    """Keeps only `fields`, in the from_model's field order."""
    kept = tuple(fields)

    def step(node: ir.Node) -> ir.Node:
        return ir.Pick(input=node, fields=kept)

    return step


def where(condition: ir.Condition) -> Step:
    """Keeps only the from_model rows for which `condition` is true; see `conditions`.

    Each kept row still gives one View result. Only a View's own pipeline may
    filter, not a nested `resolve` pipeline or a WriteModel.
    """

    def step(node: ir.Node) -> ir.Node:
        return ir.Where(input=node, condition=condition)

    return step


def require(fields: FieldName | ir.Select) -> Step:
    """Narrows the field named `fields`, or every field `fields` selects, from
    `X | None` to `X`, e.g. a submitted campaign's `name`.

    A required Reference, resolved or reversed one-to-one, holds its Entity
    rather than `None`. Requiring drops no row: a View result whose field is
    `None` is an unmet requirement, which the InMemoryViewEngine reports and a
    mapping function raises. Requiring a field that is not optional, such as a
    reversed many-to-one Reference, or in a WriteModel, is a diagnostic.
    """

    def step(node: ir.Node) -> ir.Node:
        return ir.Require(input=node, fields=fields)

    return step


class Selecting:
    """Builds a Select, for a step that acts on several fields.

    >>> select(lambda field: field.name.root.endswith("_at"))
    >>> select.all()
    """

    def __call__(self, predicate: ir.FieldPredicate) -> ir.Select:
        """The fields `predicate` accepts."""
        return ir.Select(predicate=predicate)

    @staticmethod
    def all() -> ir.Select:
        """Every field."""
        return ir.Select(predicate=_every_field)


def _every_field(_field: ir.RelationField) -> bool:
    return True


select = Selecting()


def references() -> ir.References:
    """Every Reference, for `resolve`: fields typed `X` or `X | None` for an ID `X`.

    Not a predicate for `select`, since which types are IDs depends on the
    catalog's `IdBase`.
    """
    return ir.References()


def resolve(
    fields: ir.Select | ir.References,
    *then: Step,
    model_name: ir.NestedModelName
    | Callable[[FieldName], ir.NestedModelName]
    | None = None,
) -> Step:
    """Replaces each Reference in `fields` with the Entity it points to.

    A `department_id` field becomes `department`. The steps in `then` form a
    pipeline applied to each referenced Entity; without them, the field holds the
    Entity itself.

    With steps, the field holds a generated nested model, named after the field:
    `Department`. `model_name` names it instead: a NestedModelName when this
    resolves one Reference, or a function from each resolved field's final name.
    """
    # `model_name` is optional, unlike TY-k8 asks, so that the common call stays
    # short.
    nested = pipeline(*then)
    naming = _model_naming(model_name)

    def step(node: ir.Node) -> ir.Node:
        return ir.Resolve(input=node, fields=fields, then=nested, model_name=naming)

    return step


def reverse(
    entity: type[pydantic.BaseModel],
    *then: Step,
    name: FieldName | None = None,
    via_field: ir.ViaField = ir.ViaField.OMIT,
    model_name: ir.NestedModelName
    | Callable[[FieldName], ir.NestedModelName]
    | None = None,
) -> Step:
    """Adds a field holding what references the subject by `entity`'s one
    Reference to it.

    `entity` must have exactly one Reference to the subject, of either
    Cardinality; with several, choose one with `reverse_via`. For a one-to-one
    Reference (see `OneToOneMarker`) the field holds the `entity`, or `None` when
    none references the subject, and is named after `entity` in snake_case, e.g.
    `meta_campaign` for `MetaCampaign`. For a many-to-one Reference it holds every
    `entity` referencing the subject, in a `SortedSequence` ascending by the
    `entity`'s `id`, empty when there is none, and is named in the plural, e.g.
    `ads` for `Ad`. `name` names the field instead.

    The Reference followed holds the subject's own `id`, so by default
    (`via_field=ViaField.OMIT`) it is dropped from each `entity` before the steps
    in `then` run, and the field holds a generated nested model, even with no
    steps. `via_field=ViaField.KEEP` keeps it; then without steps the field
    holds the Entities themselves.

    The steps in `then` form a pipeline applied to `entity`, or for a many-to-one
    Reference to each `entity`, which may resolve and reverse in turn but not
    filter with `where`.

    A nested model is named after the field, in the singular for a many-to-one
    Reference: `Ad` for `ads`. `model_name` names it instead.
    """
    # `name`, `via_field` and `model_name` are optional, unlike TY-k8 asks, so
    # that the common call stays short.
    return _Reversal(
        entity=entity,
        via=ir.SoleReference(),
        name=ir.DefaultName() if name is None else name,
        via_field=via_field,
        model_name=_model_naming(model_name),
    ).step(then)


def reverse_via(
    entity: type[pydantic.BaseModel],
    via: FieldName,
    *then: Step,
    name: FieldName | None = None,
    via_field: ir.ViaField = ir.ViaField.OMIT,
    model_name: ir.NestedModelName
    | Callable[[FieldName], ir.NestedModelName]
    | None = None,
) -> Step:
    """Like `reverse`, following `entity`'s Reference `via` backwards.

    For an `entity` with several References to the subject. By default `via` is
    dropped from each `entity`, as for `reverse`.
    """
    return _Reversal(
        entity=entity,
        via=via,
        name=ir.DefaultName() if name is None else name,
        via_field=via_field,
        model_name=_model_naming(model_name),
    ).step(then)


class _Reversal(pydantic.BaseModel, frozen=True):
    """What a `reverse` or `reverse_via` follows backwards, and how it names the
    field it adds and that field's nested model."""

    entity: type[pydantic.BaseModel]
    via: FieldName | ir.SoleReference
    name: FieldName | ir.DefaultName
    via_field: ir.ViaField
    model_name: ir.ModelNaming

    def step(self, then: Iterable[Step]) -> Step:
        nested = pipeline(*then)

        def step(node: ir.Node) -> ir.Node:
            return ir.Reverse(
                input=node,
                entity=self.entity,
                via=self.via,
                then=nested,
                name=self.name,
                via_field=self.via_field,
                model_name=self.model_name,
            )

        return step


def _model_naming(
    model_name: ir.NestedModelName | Callable[[FieldName], ir.NestedModelName] | None,
) -> ir.ModelNaming:
    return ir.DefaultModelName() if model_name is None else model_name


def flatten(fields: FieldName | ir.Select) -> Step:
    """Replaces the resolved field named `fields`, or every resolved field `fields`
    selects, with the fields of the Entity it holds, in its place.

    `resolve(select(...), omit("id"))` then `flatten("department")` gives the
    Department's `name` at top level. A Select passes over the fields that are not
    resolved; naming one is a diagnostic. A lifted field may not take a name the
    relation already has: rename or omit it in the resolve's nested pipeline. A
    field lifted out of an optional Reference is optional, `None` when the
    Reference is. A lifted Reference can be resolved, and a lifted resolved field
    flattened, like any other. A field holding a SortedSequence of Entities holds
    no one Entity to lift fields out of, so it cannot be flattened, nor lifted.
    """

    def step(node: ir.Node) -> ir.Node:
        return ir.Flatten(input=node, fields=fields)

    return step


def is_primary_key(field: ir.RelationField) -> bool:
    """Whether `field` is the primary key, under whatever name it has been renamed to.

    Like a Reference, it is told apart by where its value comes from: the
    subject's `id` field. A Reference renamed to `id` is not the primary key.
    """
    match field:
        case ir.Field(value=ir.SubjectField(field=read) | ir.RequiredField(field=read)):
            return read == EntityNode.primary_key
        case ir.Field() | ir.NestedField():
            return False


def pipeline(*steps: Step) -> Step:
    """Applies `steps` left to right. An empty pipeline is the identity."""

    def step(node: ir.Node) -> ir.Node:
        return functools.reduce(lambda acc, next_step: next_step(acc), steps, node)

    return step


class Query(pydantic.BaseModel, frozen=True):
    """A model and the steps applied to it: what a View or WriteModel reads.

    Only a Query has a from_model. A nested pipeline, e.g. in `resolve`, starts
    from the Entity it is given, so it takes Steps.
    """

    from_model: type[pydantic.BaseModel]
    step: Step

    def then(self, *steps: Step) -> Query:
        """This query followed by `steps`, e.g. a shared filter extended by one View.

        >>> active = from_(Company, where(...))
        >>> active.then(omit(FieldName("secret")))
        """
        return Query(from_model=self.from_model, step=pipeline(self.step, *steps))

    def node(self) -> ir.Node:
        """The node tree the steps build over every field of `from_model`."""
        return self.step(ir.FromModel(from_model=self.from_model))


def from_(model: type[pydantic.BaseModel], *steps: Step) -> Query:
    """A query over every field of `model`, followed by `steps` left to right.

    `model` is any Pydantic model, often an Entity. A View over a model that is not
    an Entity cannot be run by the InMemoryViewEngine.
    """
    return Query(from_model=model, step=pipeline(*steps))
