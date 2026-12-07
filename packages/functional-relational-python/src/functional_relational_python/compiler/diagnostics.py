import pydantic

from functional_relational_python.compiler import model_names
from functional_relational_python.entity_graph.entity_graph import (
    FieldName,
    RuntimeAnnotation,
)
from functional_relational_python.entity_graph.id import IdType
from functional_relational_python.pipeline import ir
from functional_relational_python.pipeline.constraints import ConditionOwner
from functional_relational_python.pipeline.unions import UnionName
from functional_relational_python.pipeline.views import ViewName
from functional_relational_python.pipeline.write_models import (
    DefinitionName,
    WriteModelName,
)
from functional_relational_python.support.diagnostic import (
    Diagnostic,
    DiagnosticMessage,
)


class UnknownField(pydantic.BaseModel, Diagnostic, frozen=True):
    """A step names a field the relation does not have at that point."""

    owner: ConditionOwner
    from_model: ir.FromModelName
    field: FieldName
    valid: tuple[FieldName, ...]

    def describe(self) -> DiagnosticMessage:
        valid = ", ".join(f"'{name.root}'" for name in self.valid)
        return DiagnosticMessage(
            f"{self.owner.root}: {self.from_model.root} has no field "
            f"'{self.field.root}'. Valid fields: {valid}."
        )


class RenameOntoExistingField(pydantic.BaseModel, Diagnostic, frozen=True):
    """A rename's new name is a field the relation already has at that point."""

    view: DefinitionName
    renamed: FieldName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot rename '{self.renamed.root}' to "
            f"'{self.field.root}', because it already has a field "
            f"'{self.field.root}'."
        )


class NotAReference(pydantic.BaseModel, Diagnostic, frozen=True):
    """`resolve` selected a field that is not typed with an ID type, optional or
    not."""

    view: DefinitionName
    from_model: ir.FromModelName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot resolve {self.from_model.root}.{self.field.root}, "
            "because it is not a Reference."
        )


class UnresolvableReference(pydantic.BaseModel, Diagnostic, frozen=True):
    """`resolve` selected a Reference whose ID type keys no Entity."""

    view: DefinitionName
    from_model: ir.FromModelName
    field: FieldName
    id_type: IdType

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot resolve {self.from_model.root}.{self.field.root}, "
            f"because {self.id_type.__qualname__} is the primary key of no entity."
        )


class ResolvedNameCollision(pydantic.BaseModel, Diagnostic, frozen=True):
    """A resolved field's new name is a field the relation already has."""

    view: DefinitionName
    from_model: ir.FromModelName
    field: FieldName
    existing: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: resolving {self.from_model.root}.{self.field.root} "
            f"would name it '{self.existing.root}', but {self.from_model.root} already "
            f"has a field '{self.existing.root}'."
        )


class ModelNameForSeveralModels(pydantic.BaseModel, Diagnostic, frozen=True):
    """A `resolve` creating several nested models gives them all one
    `model_name`, so they would share a class name."""

    view: DefinitionName
    from_model: ir.FromModelName
    name: ir.NestedModelName
    fields: tuple[FieldName, ...]

    def describe(self) -> DiagnosticMessage:
        fields = ", ".join(f"{self.from_model.root}.{f.root}" for f in self.fields)
        return DiagnosticMessage(
            f"{self.view.root}: model_name='{self.name.root}' would name the models "
            f"nested in each of {fields}. Give model_name= a function of the field "
            "name instead."
        )


class ModelNameWithoutNestedModel(pydantic.BaseModel, Diagnostic, frozen=True):
    """`model_name` is given to a step that creates no nested model: without
    steps of its own, its field holds the Entity itself."""

    view: DefinitionName
    step: ir.CreatingStep

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: {self.step.root} creates no nested model, so "
            "model_name= has nothing to name. Give it steps, or drop model_name=."
        )


class ReverseFromNonEntity(pydantic.BaseModel, Diagnostic, frozen=True):
    """`reverse` was applied to a subject that is not an Entity, so no Reference
    can point to it."""

    view: DefinitionName
    from_model: ir.FromModelName
    entity: type[pydantic.BaseModel]

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot reverse {self.entity.__qualname__} onto "
            f"{self.from_model.root}, because {self.from_model.root} is not an entity."
        )


class ReverseOfNonEntity(pydantic.BaseModel, Diagnostic, frozen=True):
    """`reverse` named a model that is not an Entity in the EntityGraph."""

    view: DefinitionName
    from_model: ir.FromModelName
    entity: type[pydantic.BaseModel]

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot reverse {self.entity.__qualname__} onto "
            f"{self.from_model.root}, because {self.entity.__qualname__} is not an "
            "entity."
        )


class NoReferenceToSubject(pydantic.BaseModel, Diagnostic, frozen=True):
    """`reverse` named an Entity with no Reference to the subject."""

    view: DefinitionName
    from_model: ir.FromModelName
    entity: type[pydantic.BaseModel]

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot reverse {self.entity.__qualname__} onto "
            f"{self.from_model.root}, because it has no Reference to "
            f"{self.from_model.root}."
        )


class AmbiguousReverse(pydantic.BaseModel, Diagnostic, frozen=True):
    """`reverse` named an Entity with several References to the subject, of
    either Cardinality, without choosing one with `reverse_via`."""

    view: DefinitionName
    from_model: ir.FromModelName
    entity: type[pydantic.BaseModel]
    references: tuple[FieldName, ...]

    def describe(self) -> DiagnosticMessage:
        fields = ", ".join(f"'{field.root}'" for field in self.references)
        return DiagnosticMessage(
            f"{self.view.root}: cannot reverse {self.entity.__qualname__} onto "
            f"{self.from_model.root}, because each of {fields} is a Reference to "
            f"{self.from_model.root}. Choose one with reverse_via."
        )


class NotAReferenceToSubject(pydantic.BaseModel, Diagnostic, frozen=True):
    """`reverse_via` named a field that is not one of the Entity's References to
    the subject. `valid` are those it has."""

    view: DefinitionName
    from_model: ir.FromModelName
    entity: type[pydantic.BaseModel]
    field: FieldName
    valid: tuple[FieldName, ...]

    def describe(self) -> DiagnosticMessage:
        valid = ", ".join(f"'{field.root}'" for field in self.valid)
        return DiagnosticMessage(
            f"{self.view.root}: cannot reverse {self.entity.__qualname__}."
            f"{self.field.root} onto {self.from_model.root}, because it is not a "
            f"Reference to {self.from_model.root}. Valid fields: {valid}."
        )


class ReverseOntoExistingField(pydantic.BaseModel, Diagnostic, frozen=True):
    """A reversed field's name is a field the relation already has."""

    view: DefinitionName
    from_model: ir.FromModelName
    entity: type[pydantic.BaseModel]
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: reversing {self.entity.__qualname__} would name it "
            f"'{self.field.root}', but {self.from_model.root} already has a field "
            f"'{self.field.root}'."
        )


class NotAResolvedField(pydantic.BaseModel, Diagnostic, frozen=True):
    """`flatten` named or selected a field that holds no resolved Entity."""

    view: DefinitionName
    from_model: ir.FromModelName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot flatten {self.from_model.root}.{self.field.root}, "
            "because it is not a resolved Reference."
        )


class FlattenCollection(pydantic.BaseModel, Diagnostic, frozen=True):
    """`flatten` named a field holding a SortedSequence of Entities, which has no
    one Entity to lift fields out of."""

    view: DefinitionName
    from_model: ir.FromModelName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot flatten {self.from_model.root}.{self.field.root}, "
            "because it holds several entities, not one."
        )


class LiftedCollection(pydantic.BaseModel, Diagnostic, frozen=True):
    """A field `flatten` would lift out of `flattened` holds a SortedSequence of
    Entities, which cannot be found through the Entity `flattened` holds."""

    view: DefinitionName
    flattened: FieldName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot lift '{self.field.root}' out of "
            f"'{self.flattened.root}', because it holds several entities. Omit it "
            "in the nested pipeline of the resolve, or do not flatten."
        )


class FlattenOntoExistingField(pydantic.BaseModel, Diagnostic, frozen=True):
    """A field `flatten` lifts out of `flattened` has the name of a field the
    relation already has, or of one lifted before it."""

    view: DefinitionName
    flattened: FieldName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot lift '{self.field.root}' out of "
            f"'{self.flattened.root}', because it already has a field "
            f"'{self.field.root}'. Rename or omit it in the nested pipeline of the "
            "resolve."
        )


class SharedModelName(pydantic.BaseModel, Diagnostic, frozen=True):
    """A View and a WriteModel have the same name, so their models would too.

    Reported once per name, however many Views and WriteModels share it.
    """

    view: DefinitionName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: a View and a WriteModel are both named "
            f"'{self.view.root}'. Model names must be unique across Views and "
            "WriteModels."
        )


class RetypeInView(pydantic.BaseModel, Diagnostic, frozen=True):
    """A View's pipeline retypes a field. Its mapping copies each value unchanged,
    so it cannot convert one to another type."""

    view: ViewName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: a View cannot retype its fields, because its "
            "mapping copies each value unchanged. Retype in a WriteModel instead."
        )


class RetypeNestedField(pydantic.BaseModel, Diagnostic, frozen=True):
    """`retype` selected a resolved field typed by the model of a nested pipeline.

    That model is generated, so there is no type to give `transform`.
    """

    view: DefinitionName
    from_model: ir.FromModelName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot retype {self.from_model.root}.{self.field.root}, "
            "because its type is the model of a nested pipeline."
        )


class BaseFieldTypeMismatch(pydantic.BaseModel, Diagnostic, frozen=True):
    """A kept field's type differs from the type the definition's base declares
    for it, so the generated model could not inherit it."""

    view: DefinitionName
    base: type[pydantic.BaseModel]
    field: FieldName
    declared: RuntimeAnnotation
    kept: RuntimeAnnotation

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: the base {self.base.__qualname__} declares "
            f"'{self.field.root}' as {self.declared!r}, but the kept field is "
            f"{self.kept!r}."
        )


class BaseFieldIsNestedModel(pydantic.BaseModel, Diagnostic, frozen=True):
    """A kept field the definition's base declares is a resolved field typed by a
    nested generated model, which the base cannot declare."""

    view: DefinitionName
    base: type[pydantic.BaseModel]
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: the base {self.base.__qualname__} declares "
            f"'{self.field.root}', but the kept field is typed by a nested "
            "generated model."
        )


class DefaultText(pydantic.RootModel[str], frozen=True):
    """How a default's value reads in a diagnostic: its `repr`."""

    @staticmethod
    def of(value: ir.UncheckedDefault) -> DefaultText:
        return DefaultText(repr(value))


class NonLiteralDefault(pydantic.BaseModel, Diagnostic, frozen=True):
    """`default` got a value that is not a literal a generated model can write out."""

    view: DefinitionName
    value: DefaultText

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot use {self.value.root} as a default. A default "
            "is None, MISSING, a finite number, a string, a boolean, an empty list "
            "or dict, or an enum member."
        )


class AddOntoExistingField(pydantic.BaseModel, Diagnostic, frozen=True):
    """`add` named a field the relation already has at that point."""

    view: DefinitionName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot add '{self.field.root}', because it already "
            f"has a field '{self.field.root}'."
        )


class AddWithoutDefault(pydantic.BaseModel, Diagnostic, frozen=True):
    """A View's `add` gave no default, so its mapping has nothing to fill the
    field with."""

    view: ViewName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot add '{self.field.root}' without a default, "
            "because a View's mapping fills an added field with its default."
        )


class WhereInWriteModel(pydantic.BaseModel, Diagnostic, frozen=True):
    """A WriteModel's pipeline filters. A WriteModel has no rows to keep."""

    view: WriteModelName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: a WriteModel cannot filter with `where`, because it is "
            "a write model with no rows to keep."
        )


class WhereInNestedPipeline(pydantic.BaseModel, Diagnostic, frozen=True):
    """A nested pipeline of `resolve` or `reverse` filters. Each looked-up Entity
    is one field, or one element of a field, of a View result, so there is no row
    to drop."""

    view: DefinitionName
    from_model: ir.FromModelName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot filter the resolved or reversed "
            f"{self.from_model.root} with "
            "`where`, because only a View's own pipeline can filter its rows."
        )


class NotAFromModelColumn(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Condition names a field whose value is not one of the from_model's own
    fields: a resolved, reversed or added field."""

    owner: ConditionOwner
    from_model: ir.FromModelName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.owner.root}: a condition cannot use '{self.field.root}', because "
            f"its value is not one of {self.from_model.root}'s own fields."
        )


class LiteralText(pydantic.RootModel[str], frozen=True):
    """How a Condition's literal reads in a diagnostic: its `repr`."""

    @staticmethod
    def of(value: ir.UncheckedLiteral) -> LiteralText:
        return LiteralText(repr(value))


class NonLiteralConditionValue(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Condition compares with a value that generated code cannot write out."""

    owner: ConditionOwner
    value: LiteralText

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.owner.root}: a condition cannot compare with {self.value.root}. "
            "A literal is None, a boolean, a finite number, a string, an enum "
            "member, or a RootModel of one of these."
        )


class LiteralTypeMismatch(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Condition compares a field with a literal that is not an instance of the
    field's type, or with `None` when the field is not optional."""

    owner: ConditionOwner
    from_model: ir.FromModelName
    field: FieldName
    annotation: RuntimeAnnotation
    value: LiteralText

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.owner.root}: a condition compares {self.from_model.root}."
            f"{self.field.root}, typed {self.annotation!r}, with {self.value.root}, "
            "which is not of that type."
        )


class ComparedTypesDiffer(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Condition compares two fields of different types, apart from either being
    optional."""

    owner: ConditionOwner
    from_model: ir.FromModelName
    field: FieldName
    annotation: RuntimeAnnotation
    other: FieldName
    other_annotation: RuntimeAnnotation

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.owner.root}: a condition compares {self.from_model.root}."
            f"{self.field.root}, typed {self.annotation!r}, with "
            f"'{self.other.root}', typed {self.other_annotation!r}."
        )


class OrderingOnOptionalField(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Condition orders an optional field, which may be `None`, and `None` has
    no order."""

    owner: ConditionOwner
    from_model: ir.FromModelName
    field: FieldName
    operator: ir.ComparisonOperator

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.owner.root}: cannot compare {self.from_model.root}.{self.field.root} "
            f"with '{self.operator.value}', because it is optional."
        )


class UnorderedFieldType(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Condition orders a field whose type defines no such ordering."""

    owner: ConditionOwner
    from_model: ir.FromModelName
    field: FieldName
    annotation: RuntimeAnnotation
    operator: ir.ComparisonOperator

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.owner.root}: cannot compare {self.from_model.root}.{self.field.root} "
            f"with '{self.operator.value}', because its type {self.annotation!r} "
            "does not define it."
        )


class RequireInWriteModel(pydantic.BaseModel, Diagnostic, frozen=True):
    """A WriteModel's pipeline requires a field. A WriteModel has no values to
    require."""

    view: WriteModelName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: a WriteModel cannot `require` a field, because it is "
            "a write model with no values to require."
        )


class RequireOnRequiredField(pydantic.BaseModel, Diagnostic, frozen=True):
    """`require` named or selected a field whose type does not admit `None`, so
    there is nothing to narrow."""

    view: DefinitionName
    from_model: ir.FromModelName
    field: FieldName
    annotation: RuntimeAnnotation

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot require {self.from_model.root}.{self.field.root}, "
            f"because its type {self.annotation!r} is already required."
        )


class RequireOnAlwaysNoneField(pydantic.BaseModel, Diagnostic, frozen=True):
    """`require` named or selected a field a `where` keeps only `None` in, so the
    requirement is never met."""

    view: DefinitionName
    from_model: ir.FromModelName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot require {self.from_model.root}.{self.field.root}, "
            "because a `where` keeps only the rows where it is None, so the "
            "requirement is never met."
        )


class RequireAddedField(pydantic.BaseModel, Diagnostic, frozen=True):
    """`require` named or selected a field `add` declared, which has no value from
    the subject to require."""

    view: DefinitionName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: cannot require '{self.field.root}', because `add` "
            "declared it, so it has no value to require."
        )


class VariantWithoutDiscriminator(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Union's Variant, or a View or WriteModel of a Union nested in it, has no
    field named like the Union's Discriminator."""

    view: UnionName
    variant: ViewName | WriteModelName
    discriminator: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: the Variant {self.variant.root} has no field "
            f"'{self.discriminator.root}', the Union's Discriminator."
        )


class UntaggedVariant(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Union's Variant, or a View or WriteModel of a Union nested in it, types the
    Discriminator by something other than one Tag: a `Literal` of one enum
    member, string or integer."""

    view: UnionName
    variant: ViewName | WriteModelName
    discriminator: FieldName
    annotation: RuntimeAnnotation

    def describe(self) -> DiagnosticMessage:
        # A View narrows a from_model column to its Tag, a WriteModel, with no Filters,
        # retypes it.
        match self.variant:
            case ViewName():
                fix = "Narrow it to one value with `where`"
            case WriteModelName():
                fix = "Type it with `retype_to`"
        return DiagnosticMessage(
            f"{self.view.root}: the Variant {self.variant.root} types "
            f"'{self.discriminator.root}' {self.annotation!r}, which is not one Tag. "
            f"{fix}, or declare it with `add`, as a Literal of one enum member, "
            "string or integer."
        )


class TagText(pydantic.RootModel[str], frozen=True):
    """How a Tag reads in a diagnostic: its `repr`."""

    @staticmethod
    def of(tag: object) -> TagText:
        return TagText(repr(tag))


class FieldDefaultText(pydantic.RootModel[str], frozen=True):
    """How a field's default reads in a diagnostic: as a generated model writes
    it."""

    @staticmethod
    def of(default: ir.DefaultValue | ir.NoDefault) -> FieldDefaultText:
        match default:
            case ir.NoDefault():
                return FieldDefaultText("no default")
            case ir.ScalarDefault(root=value):
                return FieldDefaultText(repr(value))
            case ir.EnumDefault(member=member):
                return FieldDefaultText(repr(member))
            case ir.MissingDefault():
                return FieldDefaultText("MISSING")
            case ir.EmptyListDefault():
                return FieldDefaultText("[]")
            case ir.EmptyDictDefault():
                return FieldDefaultText("{}")


class DiscriminatorDefaultNotTag(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Union's Variant, or a View or WriteModel of a Union nested in it, gives the
    Discriminator a default other than its Tag, such as `MISSING`, so its model
    can be built without its Tag."""

    view: UnionName
    variant: ViewName | WriteModelName
    discriminator: FieldName
    tag: TagText
    default: FieldDefaultText

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: the Variant {self.variant.root} defaults "
            f"'{self.discriminator.root}' to {self.default.root}, not its Tag "
            f"{self.tag.root}. Give it no default, or its Tag."
        )


class SharedTag(pydantic.BaseModel, Diagnostic, frozen=True):
    """Several Variants of a Union have the same Tag, so a model cannot tell which
    one it is."""

    view: UnionName
    discriminator: FieldName
    tag: TagText
    variants: tuple[ViewName | WriteModelName | UnionName, ...]

    def describe(self) -> DiagnosticMessage:
        variants = ", ".join(variant.root for variant in self.variants)
        return DiagnosticMessage(
            f"{self.view.root}: the Variants {variants} all have the Tag "
            f"{self.tag.root} for '{self.discriminator.root}'. Each Variant needs "
            "its own Tag."
        )


class NestedUnionTagsDiffer(pydantic.BaseModel, Diagnostic, frozen=True):
    """The Views or WriteModels of a Union nested in another have different Tags for
    the outer Union's Discriminator, so the nested Union has no one Tag there."""

    view: UnionName
    nested: UnionName
    discriminator: FieldName
    tags: tuple[TagText, ...]

    def describe(self) -> DiagnosticMessage:
        tags = ", ".join(tag.root for tag in self.tags)
        return DiagnosticMessage(
            f"{self.view.root}: the Variants of the nested Union "
            f"{self.nested.root} have the Tags {tags} for "
            f"'{self.discriminator.root}', but a nested Union's Variants need one "
            "Tag."
        )


class VariantFromModelsDiffer(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Union's Variants read different from_models. `from_models` has the from_model of
    each of `variants`, in turn."""

    view: UnionName
    variants: tuple[ViewName | UnionName, ...]
    from_models: tuple[ir.FromModelName, ...]

    def describe(self) -> DiagnosticMessage:
        read = ", ".join(
            f"{variant.root} reads {from_model.root}"
            for variant, from_model in zip(self.variants, self.from_models, strict=True)
        )
        return DiagnosticMessage(
            f"{self.view.root}: its Variants read different from_models: {read}. "
            "Every Variant of a Union reads one from_model."
        )


class ViewsMixedWithWriteModels(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Union has both Views (or Unions of them) and WriteModels (or Unions of
    them) as Variants."""

    view: UnionName
    views: tuple[ViewName | UnionName, ...]
    write_models: tuple[WriteModelName | UnionName, ...]

    def describe(self) -> DiagnosticMessage:
        views = ", ".join(view.root for view in self.views)
        write_models = ", ".join(write_model.root for write_model in self.write_models)
        return DiagnosticMessage(
            f"{self.view.root}: its Variants mix Views ({views}) with WriteModels "
            f"({write_models}). A Union's Variants are all read models or all write "
            "models."
        )


class UnreachableVariant(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Union's Variant comes after `kept_by`, which keeps every row, so it is
    the result of none."""

    view: UnionName
    variant: ViewName | UnionName
    kept_by: ViewName | UnionName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: the Variant {self.variant.root} is never a result, "
            f"because {self.kept_by.root} before it keeps every row. Filter "
            f"{self.kept_by.root} with `where`, or move it last."
        )


class WriteModelUnionInViews(pydantic.BaseModel, Diagnostic, frozen=True):
    """`compile_views` was given a Union of WriteModels. It compiles read models
    only, so it would leave the Union out."""

    view: UnionName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: a Union of WriteModels is a WriteModel, but "
            "`compile_views` compiles read models only. Compile it with "
            "`compile_catalog`."
        )


class SharedUnionName(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Union has the name of a View, a WriteModel or another Union, so their
    models would too. Reported once per name."""

    view: UnionName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: a Union shares the name '{self.view.root}' with a "
            "View, a WriteModel or another Union. Model names must be unique across "
            "Views, WriteModels and Unions."
        )


type CompileDiagnostic = (
    UnknownField
    | RenameOntoExistingField
    | model_names.InvalidFieldName
    | model_names.InvalidModelName
    | model_names.InvalidNestedModelName
    | NotAReference
    | UnresolvableReference
    | ResolvedNameCollision
    | ModelNameForSeveralModels
    | ModelNameWithoutNestedModel
    | ReverseFromNonEntity
    | ReverseOfNonEntity
    | NoReferenceToSubject
    | AmbiguousReverse
    | NotAReferenceToSubject
    | ReverseOntoExistingField
    | NotAResolvedField
    | FlattenCollection
    | LiftedCollection
    | FlattenOntoExistingField
    | NonLiteralDefault
    | AddOntoExistingField
    | AddWithoutDefault
    | SharedModelName
    | RetypeInView
    | RetypeNestedField
    | BaseFieldTypeMismatch
    | BaseFieldIsNestedModel
    | WhereInWriteModel
    | WhereInNestedPipeline
    | NotAFromModelColumn
    | NonLiteralConditionValue
    | LiteralTypeMismatch
    | ComparedTypesDiffer
    | OrderingOnOptionalField
    | UnorderedFieldType
    | RequireInWriteModel
    | RequireOnRequiredField
    | RequireOnAlwaysNoneField
    | RequireAddedField
    | model_names.InvalidUnionName
    | VariantWithoutDiscriminator
    | UntaggedVariant
    | DiscriminatorDefaultNotTag
    | SharedTag
    | NestedUnionTagsDiffer
    | VariantFromModelsDiffer
    | ViewsMixedWithWriteModels
    | UnreachableVariant
    | SharedUnionName
    | WriteModelUnionInViews
)
